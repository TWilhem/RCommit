//! drip-commit : planifie des commits « au goutte-à-goutte ».
//!
//! 1. Tu sélectionnes des fichiers entiers ou des lignes précises dans le TUI.
//! 2. Tu associes un message de commit à chaque sélection (un « chunk »).
//! 3. Lancé (`r`), le programme commite les chunks un par un ; le délai avant
//!    chaque commit = nombre de caractères du chunk × secondes-par-caractère.
//!
//! Les commits partiels sont construits directement dans l'index (blobs),
//! sans toucher à ton répertoire de travail.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use ratatui::crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span, Text};
use ratatui::widgets::{Block, Clear, List, ListItem, ListState, Paragraph, Wrap};
use ratatui::{DefaultTerminal, Frame};
use serde::{Deserialize, Serialize};
use similar::{capture_diff_slices, Algorithm, DiffOp};

const PLAN_FILE: &str = ".drip-commit.json";

// ───────────────────────────── Git ─────────────────────────────

struct Git {
    root: PathBuf,
}

struct FileEntry {
    path: String,
    status: String,
}

impl Git {
    fn open(start: &Path) -> Result<Self> {
        let out = Command::new("git")
            .arg("-C")
            .arg(start)
            .args(["rev-parse", "--show-toplevel"])
            .output()
            .context("impossible de lancer git")?;
        if !out.status.success() {
            bail!("{} n'est pas dans un dépôt git", start.display());
        }
        Ok(Self {
            root: PathBuf::from(String::from_utf8_lossy(&out.stdout).trim()),
        })
    }

    fn cmd(&self) -> Command {
        let mut c = Command::new("git");
        c.arg("-C").arg(&self.root);
        c
    }

    fn run(&self, args: &[&str]) -> Result<Vec<u8>> {
        let out = self.cmd().args(args).output()?;
        if !out.status.success() {
            bail!(
                "git {} : {}",
                args.join(" "),
                String::from_utf8_lossy(&out.stderr).trim()
            );
        }
        Ok(out.stdout)
    }

    fn run_stdin(&self, args: &[&str], input: &[u8]) -> Result<Vec<u8>> {
        let mut child = self
            .cmd()
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;
        child.stdin.take().ok_or_else(|| anyhow!("stdin"))?.write_all(input)?;
        let out = child.wait_with_output()?;
        if !out.status.success() {
            bail!("git {} : {}", args.join(" "), String::from_utf8_lossy(&out.stderr).trim());
        }
        Ok(out.stdout)
    }

    fn head(&self) -> Option<String> {
        let out = self.run(&["rev-parse", "--verify", "-q", "HEAD"]).ok()?;
        let s = String::from_utf8_lossy(&out).trim().to_string();
        (!s.is_empty()).then_some(s)
    }

    fn show(&self, rev: &str, path: &str) -> Option<Vec<u8>> {
        self.run(&["show", &format!("{rev}:{path}")]).ok()
    }

    fn changed_files(&self) -> Result<Vec<FileEntry>> {
        let out = self.run(&["status", "--porcelain", "-z", "-uall"])?;
        let mut it = out.split(|b| *b == 0).filter(|s| !s.is_empty());
        let mut files = vec![];
        while let Some(e) = it.next() {
            let s = String::from_utf8_lossy(e).to_string();
            if s.len() < 4 {
                continue;
            }
            let xy = s[..2].to_string();
            let path = s[3..].to_string();
            if xy.contains('R') || xy.contains('C') {
                it.next(); // chemin d'origine
            }
            if path == PLAN_FILE {
                continue;
            }
            files.push(FileEntry { path, status: xy });
        }
        files.sort_by(|a, b| a.path.cmp(&b.path));
        Ok(files)
    }

    /// Évite de polluer `git status` avec notre fichier de plan.
    fn exclude_plan_file(&self) {
        if let Ok(out) = self.run(&["rev-parse", "--git-path", "info/exclude"]) {
            let rel = String::from_utf8_lossy(&out).trim().to_string();
            let p = if Path::new(&rel).is_absolute() { PathBuf::from(rel) } else { self.root.join(rel) };
            let cur = fs::read_to_string(&p).unwrap_or_default();
            if !cur.lines().any(|l| l.trim() == PLAN_FILE) {
                if let Some(dir) = p.parent() {
                    let _ = fs::create_dir_all(dir);
                }
                let _ = fs::write(&p, format!("{cur}{}{PLAN_FILE}\n", if cur.is_empty() || cur.ends_with('\n') { "" } else { "\n" }));
            }
        }
    }
}

// ─────────────────────── Modèle : plan & chunks ───────────────────────

#[derive(Serialize, Deserialize, Clone)]
enum Target {
    Whole,
    /// Indices de lignes (base 0) dans le fichier du répertoire de travail.
    Lines(Vec<usize>),
}

#[derive(Serialize, Deserialize, Clone)]
struct Item {
    path: String,
    target: Target,
}

#[derive(Serialize, Deserialize, Clone)]
struct Chunk {
    /// Identifiant stable : le compte à rebours n'est relancé que si le chunk à commiter change.
    #[serde(default)]
    id: u64,
    message: String,
    items: Vec<Item>,
    chars: usize,
    done: bool,
    commit: Option<String>,
}

#[derive(Serialize, Deserialize)]
struct Plan {
    /// HEAD au moment de la création du plan : référence pour construire les commits partiels.
    base: Option<String>,
    secs_per_char: f64,
    min_delay: f64,
    max_delay: f64,
    chunks: Vec<Chunk>,
}

#[derive(Clone, Default)]
struct Sel {
    all: bool,
    lines: BTreeSet<usize>,
}

// ─────────────── Construction du contenu partiel d'un fichier ───────────────

fn push_line(out: &mut String, l: &str) {
    if !out.is_empty() && !out.ends_with('\n') {
        out.push('\n');
    }
    out.push_str(l);
}

/// Contenu indexé = ancien contenu (base) + uniquement les lignes sélectionnées du nouveau.
fn build_content(old: &[u8], new: &[u8], sel: &Sel) -> Result<Vec<u8>> {
    if sel.all {
        return Ok(new.to_vec());
    }
    let old_s = std::str::from_utf8(old).context("base non UTF-8")?;
    let new_s = std::str::from_utf8(new).context("fichier non UTF-8")?;
    let ol: Vec<&str> = old_s.split_inclusive('\n').collect();
    let nl: Vec<&str> = new_s.split_inclusive('\n').collect();
    let mut out = String::new();
    for op in capture_diff_slices(Algorithm::Myers, &ol, &nl) {
        match op {
            DiffOp::Equal { old_index, len, .. } => {
                for l in &ol[old_index..old_index + len] {
                    push_line(&mut out, l);
                }
            }
            DiffOp::Delete { old_index, old_len, new_index } => {
                // une suppression est appliquée si une ligne voisine est sélectionnée
                let applied = sel.lines.contains(&new_index)
                    || (new_index > 0 && sel.lines.contains(&(new_index - 1)));
                if !applied {
                    for l in &ol[old_index..old_index + old_len] {
                        push_line(&mut out, l);
                    }
                }
            }
            DiffOp::Insert { new_index, new_len, .. } => {
                for i in new_index..new_index + new_len {
                    if sel.lines.contains(&i) {
                        push_line(&mut out, nl[i]);
                    }
                }
            }
            DiffOp::Replace { old_index, old_len, new_index, new_len } => {
                let any = (new_index..new_index + new_len).any(|i| sel.lines.contains(&i));
                if !any {
                    for l in &ol[old_index..old_index + old_len] {
                        push_line(&mut out, l);
                    }
                }
                for i in new_index..new_index + new_len {
                    if sel.lines.contains(&i) {
                        push_line(&mut out, nl[i]);
                    }
                }
            }
        }
    }
    Ok(out.into_bytes())
}

fn changed_lines(old: &[u8], new: &[u8]) -> HashSet<usize> {
    let (Ok(o), Ok(n)) = (std::str::from_utf8(old), std::str::from_utf8(new)) else {
        return HashSet::new();
    };
    let ol: Vec<&str> = o.split_inclusive('\n').collect();
    let nl: Vec<&str> = n.split_inclusive('\n').collect();
    let mut set = HashSet::new();
    for op in capture_diff_slices(Algorithm::Myers, &ol, &nl) {
        match op {
            DiffOp::Insert { new_index, new_len, .. } | DiffOp::Replace { new_index, new_len, .. } => {
                set.extend(new_index..new_index + new_len);
            }
            _ => {}
        }
    }
    set
}

fn file_mode(p: &Path) -> &'static str {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Ok(m) = fs::metadata(p) {
            if m.permissions().mode() & 0o111 != 0 {
                return "100755";
            }
        }
    }
    let _ = p;
    "100644"
}

/// Prépare l'index pour le chunk `idx` (cumul des chunks précédents + celui-ci) puis commite.
fn exec_chunk(git: &Git, plan: &Plan, idx: usize) -> Result<String> {
    if !git.run(&["diff", "--cached", "--name-only"])?.is_empty() {
        bail!("l'index contient déjà des changements indexés : fais `git reset` puis relance (r)");
    }
    let mut per_path: BTreeMap<String, Sel> = BTreeMap::new();
    for c in &plan.chunks[..=idx] {
        for it in &c.items {
            let s = per_path.entry(it.path.clone()).or_default();
            match &it.target {
                Target::Whole => s.all = true,
                Target::Lines(v) => s.lines.extend(v.iter().copied()),
            }
        }
    }
    let result = (|| -> Result<()> {
        let mut seen = HashSet::new();
        for it in &plan.chunks[idx].items {
            if !seen.insert(it.path.clone()) {
                continue;
            }
            let sel = &per_path[&it.path];
            let wp = git.root.join(&it.path);
            match fs::read(&wp) {
                Ok(new) => {
                    let old = plan
                        .base
                        .as_ref()
                        .and_then(|b| git.show(b, &it.path))
                        .unwrap_or_default();
                    let content = build_content(&old, &new, sel)?;
                    let sha = git.run_stdin(&["hash-object", "-w", "--stdin"], &content)?;
                    let sha = String::from_utf8_lossy(&sha).trim().to_string();
                    let mode = file_mode(&wp);
                    git.run(&["update-index", "--add", "--cacheinfo", &format!("{mode},{sha},{}", it.path)])?;
                }
                Err(_) => {
                    git.run(&["update-index", "--force-remove", "--", &it.path])?;
                }
            }
        }
        git.run(&["commit", "-q", "-m", &plan.chunks[idx].message])?;
        Ok(())
    })();
    if let Err(e) = result {
        let _ = git.run(&["reset", "-q"]);
        return Err(e);
    }
    let sha = git.run(&["rev-parse", "--short", "HEAD"])?;
    Ok(String::from_utf8_lossy(&sha).trim().to_string())
}

// ─────────────────────────────── App ───────────────────────────────

#[derive(PartialEq, Clone, Copy)]
enum Focus {
    Files,
    Code,
    Plan,
}

enum Mode {
    Normal,
    Message(String),
}

struct App {
    git: Git,
    plan: Plan,
    files: Vec<FileEntry>,
    files_state: ListState,
    focus: Focus,
    mode: Mode,
    cur_path: Option<String>,
    cur_lines: Vec<String>,
    cur_binary: bool,
    cur_changed: HashSet<usize>,
    code_state: ListState,
    anchor: Option<usize>,
    plan_state: ListState,
    draft: BTreeMap<String, Sel>,
    running: bool,
    /// (id du chunk, échéance)
    deadline: Option<(u64, Instant)>,
    status: String,
    quit: bool,
}

fn step(st: &mut ListState, len: usize, d: isize) {
    if len == 0 {
        st.select(None);
        return;
    }
    let cur = st.selected().unwrap_or(0) as isize;
    st.select(Some((cur + d).clamp(0, len as isize - 1) as usize));
}

impl App {
    fn new(git: Git) -> Result<Self> {
        git.exclude_plan_file();
        let plan_path = git.root.join(PLAN_FILE);
        let plan = match fs::read_to_string(&plan_path) {
            Ok(s) => serde_json::from_str(&s).context("plan illisible (.drip-commit.json)")?,
            Err(_) => Plan {
                base: git.head(),
                secs_per_char: 0.2,
                min_delay: 5.0,
                max_delay: 3600.0,
                chunks: vec![],
            },
        };
        let mut app = App {
            git,
            plan,
            files: vec![],
            files_state: ListState::default(),
            focus: Focus::Files,
            mode: Mode::Normal,
            cur_path: None,
            cur_lines: vec![],
            cur_binary: false,
            cur_changed: HashSet::new(),
            code_state: ListState::default(),
            anchor: None,
            plan_state: ListState::default(),
            draft: BTreeMap::new(),
            running: false,
            deadline: None,
            status: "Prêt. Tab = changer de panneau, ? = aide dans la barre du bas.".into(),
            quit: false,
        };
        app.refresh_files();
        if !app.plan.chunks.is_empty() {
            app.plan_state.select(Some(0));
        }
        Ok(app)
    }

    fn save(&self) -> Result<()> {
        fs::write(self.git.root.join(PLAN_FILE), serde_json::to_string_pretty(&self.plan)?)?;
        Ok(())
    }

    fn refresh_files(&mut self) {
        let keep = self.files_state.selected().and_then(|i| self.files.get(i)).map(|f| f.path.clone());
        match self.git.changed_files() {
            Ok(f) => self.files = f,
            Err(e) => self.status = format!("Erreur git status : {e}"),
        }
        let idx = keep
            .and_then(|k| self.files.iter().position(|f| f.path == k))
            .or(if self.files.is_empty() { None } else { Some(0) });
        self.files_state.select(idx);
        let new_path = idx.and_then(|i| self.files.get(i)).map(|f| f.path.clone());
        // même fichier affiché : on garde curseur et plage en cours (commits en arrière-plan)
        if new_path.is_none() || new_path != self.cur_path {
            self.load_current();
        }
    }

    fn load_current(&mut self) {
        self.anchor = None;
        self.cur_lines.clear();
        self.cur_changed.clear();
        self.cur_binary = false;
        let Some(i) = self.files_state.selected() else {
            self.cur_path = None;
            return;
        };
        let path = self.files[i].path.clone();
        let data = fs::read(self.git.root.join(&path)).unwrap_or_default();
        match std::str::from_utf8(&data) {
            Ok(s) => {
                self.cur_lines = s
                    .split_inclusive('\n')
                    .map(|l| l.trim_end_matches(['\n', '\r']).replace('\t', "    "))
                    .collect();
                let old = self
                    .plan
                    .base
                    .as_ref()
                    .and_then(|b| self.git.show(b, &path))
                    .unwrap_or_default();
                self.cur_changed = changed_lines(&old, &data);
            }
            Err(_) => self.cur_binary = true,
        }
        self.cur_path = Some(path);
        self.code_state.select(if self.cur_lines.is_empty() { None } else { Some(0) });
    }

    /// ligne → (numéro de chunk, terminé ?) pour le fichier courant
    fn assigned_lines(&self) -> HashMap<usize, (usize, bool)> {
        let mut m = HashMap::new();
        let Some(p) = &self.cur_path else { return m };
        for (ci, c) in self.plan.chunks.iter().enumerate() {
            for it in c.items.iter().filter(|it| &it.path == p) {
                match &it.target {
                    Target::Whole => {
                        for i in 0..self.cur_lines.len() {
                            m.entry(i).or_insert((ci + 1, c.done));
                        }
                    }
                    Target::Lines(v) => {
                        for &i in v {
                            m.entry(i).or_insert((ci + 1, c.done));
                        }
                    }
                }
            }
        }
        m
    }

    fn delay_for(&self, chars: usize) -> Duration {
        let s = (chars as f64 * self.plan.secs_per_char)
            .max(self.plan.min_delay)
            .min(self.plan.max_delay.max(self.plan.min_delay));
        Duration::from_secs_f64(s)
    }

    fn draft_items(&self) -> (Vec<Item>, usize) {
        let mut items = vec![];
        let mut chars = 0usize;
        for (path, sel) in &self.draft {
            let data = fs::read(self.git.root.join(path)).unwrap_or_default();
            if sel.all {
                chars += match std::str::from_utf8(&data) {
                    Ok(s) => s.lines().map(|l| l.chars().count()).sum(),
                    Err(_) => data.len(),
                };
                items.push(Item { path: path.clone(), target: Target::Whole });
            } else if !sel.lines.is_empty() {
                let s = String::from_utf8_lossy(&data);
                let ls: Vec<&str> = s.split_inclusive('\n').collect();
                chars += sel
                    .lines
                    .iter()
                    .filter_map(|&i| ls.get(i))
                    .map(|l| l.trim_end_matches(['\n', '\r']).chars().count())
                    .sum::<usize>();
                items.push(Item {
                    path: path.clone(),
                    target: Target::Lines(sel.lines.iter().copied().collect()),
                });
            }
        }
        (items, chars)
    }

    fn create_chunk(&mut self, msg: String) {
        let (items, chars) = self.draft_items();
        if items.is_empty() {
            self.status = "Sélection vide.".into();
            return;
        }
        let id = self.plan.chunks.iter().map(|c| c.id).max().map_or(1, |m| m + 1);
        self.plan.chunks.push(Chunk { id, message: msg, items, chars, done: false, commit: None });
        self.draft.clear();
        self.plan_state.select(Some(self.plan.chunks.len() - 1));
        let _ = self.save();
        self.status = format!("Chunk #{} ajouté ({chars} caractères).", self.plan.chunks.len());
    }

    fn commit_next(&mut self) -> bool {
        let Some(idx) = self.plan.chunks.iter().position(|c| !c.done) else {
            self.status = "Plus rien à commiter.".into();
            return false;
        };
        match exec_chunk(&self.git, &self.plan, idx) {
            Ok(sha) => {
                let c = &mut self.plan.chunks[idx];
                c.done = true;
                c.commit = Some(sha.clone());
                self.status = format!("✓ #{} commité ({sha}) : {}", idx + 1, c.message);
                self.deadline = None;
                let _ = self.save();
                self.refresh_files();
                true
            }
            Err(e) => {
                self.running = false;
                self.deadline = None;
                self.status = format!("✗ Échec du commit #{} : {e}", idx + 1);
                false
            }
        }
    }

    fn tick(&mut self) {
        if !self.running {
            return;
        }
        // Mode actif : reste armé même sans chunk en attente, et reprend
        // automatiquement dès qu'un nouveau chunk est créé.
        let Some(idx) = self.plan.chunks.iter().position(|c| !c.done) else {
            self.deadline = None;
            return;
        };
        let now = Instant::now();
        let id = self.plan.chunks[idx].id;
        let delay = self.delay_for(self.plan.chunks[idx].chars);
        let dl = match self.deadline {
            Some((i, d)) if i == id => d,
            _ => {
                let d = now + delay;
                self.deadline = Some((id, d));
                d
            }
        };
        if now >= dl {
            self.commit_next();
        }
    }

    // ───────────── clavier ─────────────

    fn on_key(&mut self, k: KeyEvent) {
        if matches!(self.mode, Mode::Message(_)) {
            self.on_key_message(k);
            return;
        }
        if k.modifiers.contains(KeyModifiers::CONTROL) && k.code == KeyCode::Char('c') {
            self.quit = true;
            return;
        }
        match k.code {
            KeyCode::Char('q') => {
                self.quit = true;
                return;
            }
            KeyCode::Tab => {
                self.focus = match self.focus {
                    Focus::Files => Focus::Code,
                    Focus::Code => Focus::Plan,
                    Focus::Plan => Focus::Files,
                };
                return;
            }
            KeyCode::BackTab => {
                self.focus = match self.focus {
                    Focus::Files => Focus::Plan,
                    Focus::Code => Focus::Files,
                    Focus::Plan => Focus::Code,
                };
                return;
            }
            KeyCode::Char('r') => {
                if self.running {
                    self.running = false;
                    self.deadline = None;
                    self.status = "⏸ Pause.".into();
                } else {
                    self.running = true;
                    self.deadline = None;
                    self.status = if self.plan.chunks.iter().any(|c| !c.done) {
                        "▶ Lancé : tu peux continuer à créer des chunks, ils seront commités à la suite.".into()
                    } else {
                        "▶ Armé : les chunks que tu créeras seront commités automatiquement.".into()
                    };
                }
                return;
            }
            KeyCode::Char('n') => {
                self.commit_next();
                return;
            }
            KeyCode::Char('+') | KeyCode::Char('=') => {
                self.plan.secs_per_char += 0.05;
                let _ = self.save();
                return;
            }
            KeyCode::Char('-') => {
                self.plan.secs_per_char = (self.plan.secs_per_char - 0.05).max(0.0);
                let _ = self.save();
                return;
            }
            KeyCode::Char('c') => {
                if self.draft_items().0.is_empty() {
                    self.status = "Rien à commiter : sélectionne d'abord des lignes (v/Espace) ou un fichier (a).".into();
                } else {
                    self.mode = Mode::Message(String::new());
                }
                return;
            }
            KeyCode::Char('x') => {
                self.draft.clear();
                self.status = "Sélection vidée.".into();
                return;
            }
            KeyCode::Char('R') => {
                self.refresh_files();
                return;
            }
            KeyCode::Char('s') => {
                self.status = match self.save() {
                    Ok(_) => "Plan sauvegardé.".into(),
                    Err(e) => format!("Erreur : {e}"),
                };
                return;
            }
            _ => {}
        }
        match self.focus {
            Focus::Files => self.key_files(k),
            Focus::Code => self.key_code(k),
            Focus::Plan => self.key_plan(k),
        }
    }

    fn on_key_message(&mut self, k: KeyEvent) {
        let Mode::Message(text) = &self.mode else { return };
        let mut text = text.clone();
        match k.code {
            KeyCode::Esc => {
                self.mode = Mode::Normal;
                return;
            }
            KeyCode::Enter => {
                let msg = text.trim().to_string();
                if !msg.is_empty() {
                    self.mode = Mode::Normal;
                    self.create_chunk(msg);
                }
                return;
            }
            KeyCode::Backspace => {
                text.pop();
            }
            KeyCode::Char(c) => text.push(c),
            _ => {}
        }
        self.mode = Mode::Message(text);
    }

    fn toggle_whole(&mut self) {
        let Some(p) = self.cur_path.clone() else { return };
        let e = self.draft.entry(p.clone()).or_default();
        e.all = !e.all;
        if !e.all && e.lines.is_empty() {
            self.draft.remove(&p);
        }
    }

    fn key_files(&mut self, k: KeyEvent) {
        let n = self.files.len();
        match k.code {
            KeyCode::Down | KeyCode::Char('j') => {
                step(&mut self.files_state, n, 1);
                self.load_current();
            }
            KeyCode::Up | KeyCode::Char('k') => {
                step(&mut self.files_state, n, -1);
                self.load_current();
            }
            KeyCode::Enter | KeyCode::Right => self.focus = Focus::Code,
            KeyCode::Char('a') => self.toggle_whole(),
            _ => {}
        }
    }

    fn add_lines(&mut self, lo: usize, hi: usize) {
        let Some(p) = self.cur_path.clone() else { return };
        let assigned = self.assigned_lines();
        let e = self.draft.entry(p).or_default();
        for i in lo..=hi {
            if !assigned.contains_key(&i) {
                e.lines.insert(i);
            }
        }
    }

    fn key_code(&mut self, k: KeyEvent) {
        let n = self.cur_lines.len();
        match k.code {
            KeyCode::Down | KeyCode::Char('j') => step(&mut self.code_state, n, 1),
            KeyCode::Up | KeyCode::Char('k') => step(&mut self.code_state, n, -1),
            KeyCode::PageDown => step(&mut self.code_state, n, 20),
            KeyCode::PageUp => step(&mut self.code_state, n, -20),
            KeyCode::Char('g') | KeyCode::Home => self.code_state.select(if n > 0 { Some(0) } else { None }),
            KeyCode::Char('G') | KeyCode::End => self.code_state.select(n.checked_sub(1)),
            KeyCode::Left => self.focus = Focus::Files,
            KeyCode::Char('a') => self.toggle_whole(),
            KeyCode::Esc => self.anchor = None,
            KeyCode::Char('v') | KeyCode::Enter => {
                let cur = self.code_state.selected().unwrap_or(0);
                match self.anchor.take() {
                    Some(a) => self.add_lines(a.min(cur), a.max(cur)),
                    None if k.code == KeyCode::Char('v') => self.anchor = Some(cur),
                    None => self.toggle_line(cur),
                }
            }
            KeyCode::Char(' ') => {
                let cur = self.code_state.selected().unwrap_or(0);
                self.toggle_line(cur);
            }
            _ => {}
        }
    }

    fn toggle_line(&mut self, i: usize) {
        let Some(p) = self.cur_path.clone() else { return };
        if self.cur_binary || i >= self.cur_lines.len() {
            return;
        }
        if self.draft.get(&p).map_or(false, |d| d.lines.contains(&i)) {
            let e = self.draft.get_mut(&p).unwrap();
            e.lines.remove(&i);
            if !e.all && e.lines.is_empty() {
                self.draft.remove(&p);
            }
        } else {
            self.add_lines(i, i);
        }
    }

    fn key_plan(&mut self, k: KeyEvent) {
        let n = self.plan.chunks.len();
        let sel = self.plan_state.selected();
        match k.code {
            KeyCode::Down | KeyCode::Char('j') => step(&mut self.plan_state, n, 1),
            KeyCode::Up | KeyCode::Char('k') => step(&mut self.plan_state, n, -1),
            KeyCode::Char('d') => {
                if let Some(i) = sel {
                    if !self.plan.chunks[i].done {
                        self.plan.chunks.remove(i);
                        step(&mut self.plan_state, self.plan.chunks.len(), 0);
                        let _ = self.save();
                    } else {
                        self.status = "Un chunk déjà commité ne peut pas être supprimé.".into();
                    }
                }
            }
            KeyCode::Char('J') | KeyCode::Char('K') => {
                if let Some(i) = sel {
                    let j = if k.code == KeyCode::Char('J') { i + 1 } else { i.wrapping_sub(1) };
                    if j < n && !self.plan.chunks[i].done && !self.plan.chunks[j].done {
                        self.plan.chunks.swap(i, j);
                        self.plan_state.select(Some(j));
                        let _ = self.save();
                    }
                }
            }
            _ => {}
        }
    }
}

// ─────────────────────────────── UI ───────────────────────────────

fn fmt_secs(s: u64) -> String {
    if s >= 3600 {
        format!("{}:{:02}:{:02}", s / 3600, (s / 60) % 60, s % 60)
    } else {
        format!("{:02}:{:02}", s / 60, s % 60)
    }
}

fn pane(title: String, focused: bool) -> Block<'static> {
    Block::bordered().title(title).border_style(Style::new().fg(if focused {
        Color::Cyan
    } else {
        Color::DarkGray
    }))
}

fn centered(area: Rect, w: u16, h: u16) -> Rect {
    let (w, h) = (w.min(area.width), h.min(area.height));
    Rect::new(area.x + (area.width - w) / 2, area.y + (area.height - h) / 2, w, h)
}

fn ui(f: &mut Frame, app: &mut App) {
    let rows = Layout::vertical([Constraint::Min(5), Constraint::Length(4), Constraint::Length(1)]).split(f.area());
    let cols = Layout::horizontal([
        Constraint::Percentage(24),
        Constraint::Percentage(46),
        Constraint::Percentage(30),
    ])
    .split(rows[0]);
    let right = Layout::vertical([Constraint::Min(5), Constraint::Length(9)]).split(cols[2]);

    // ── fichiers
    let items: Vec<ListItem> = app
        .files
        .iter()
        .map(|fe| {
            let (mut pend, mut done) = (false, false);
            for c in &app.plan.chunks {
                if c.items.iter().any(|i| i.path == fe.path) {
                    if c.done {
                        done = true
                    } else {
                        pend = true
                    }
                }
            }
            let (tag, color) = if app.draft.contains_key(&fe.path) {
                ("◆", Color::Cyan)
            } else if pend {
                ("●", Color::Yellow)
            } else if done {
                ("✓", Color::Green)
            } else {
                (" ", Color::Reset)
            };
            ListItem::new(Line::from(vec![
                Span::styled(format!("{tag} "), Style::new().fg(color)),
                Span::styled(format!("{:<2} ", fe.status.trim()), Style::new().fg(Color::DarkGray)),
                Span::raw(fe.path.clone()),
            ]))
        })
        .collect();
    let list = List::new(items)
        .block(pane(format!(" Fichiers ({}) ", app.files.len()), app.focus == Focus::Files))
        .highlight_style(Style::new().add_modifier(Modifier::BOLD).bg(Color::DarkGray))
        .highlight_symbol("▶ ");
    f.render_stateful_widget(list, cols[0], &mut app.files_state);

    // ── code
    let title = format!(" {} ", app.cur_path.clone().unwrap_or_else(|| "—".into()));
    if app.cur_binary {
        f.render_widget(
            Paragraph::new("(fichier binaire : « a » pour l'ajouter en entier)")
                .block(pane(title, app.focus == Focus::Code)),
            cols[1],
        );
    } else {
        let assigned = app.assigned_lines();
        let dsel = app.cur_path.as_ref().and_then(|p| app.draft.get(p));
        let cursor = app.code_state.selected().unwrap_or(0);
        let range = app.anchor.map(|a| (a.min(cursor), a.max(cursor)));
        let items: Vec<ListItem> = app
            .cur_lines
            .iter()
            .enumerate()
            .map(|(i, l)| {
                let mark = if app.cur_changed.contains(&i) { '+' } else { ' ' };
                let mut style = Style::default();
                let mut tag = String::new();
                if let Some(&(n, done)) = assigned.get(&i) {
                    style = Style::new().fg(if done { Color::Green } else { Color::Yellow });
                    tag = format!("#{n}");
                } else if dsel.map_or(false, |d| d.all || d.lines.contains(&i)) {
                    style = Style::new().fg(Color::Cyan);
                    tag = "◆".into();
                }
                if let Some((lo, hi)) = range {
                    if i >= lo && i <= hi {
                        style = style.add_modifier(Modifier::REVERSED);
                    }
                }
                ListItem::new(Line::from(vec![
                    Span::styled(format!("{:>4}{mark}{tag:<4}", i + 1), Style::new().fg(Color::DarkGray)),
                    Span::styled(l.clone(), style),
                ]))
            })
            .collect();
        let list = List::new(items)
            .block(pane(title, app.focus == Focus::Code))
            .highlight_style(Style::new().add_modifier(Modifier::BOLD).bg(Color::Rgb(40, 40, 60)))
            .highlight_symbol("▶");
        f.render_stateful_widget(list, cols[1], &mut app.code_state);
    }

    // ── plan
    let first_pending = app.plan.chunks.iter().position(|c| !c.done);
    let items: Vec<ListItem> = app
        .plan
        .chunks
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let (mark, color) = if c.done {
                ("✓", Color::Green)
            } else if Some(i) == first_pending {
                ("▶", Color::Yellow)
            } else {
                ("·", Color::White)
            };
            let files: Vec<String> = c
                .items
                .iter()
                .map(|it| {
                    let n = Path::new(&it.path).file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
                    match &it.target {
                        Target::Whole => n,
                        Target::Lines(v) => format!("{n}:{}l", v.len()),
                    }
                })
                .collect();
            let l1 = Line::from(vec![
                Span::styled(format!("{mark} #{} ", i + 1), Style::new().fg(color).add_modifier(Modifier::BOLD)),
                Span::raw(c.message.clone()),
            ]);
            let info = match &c.commit {
                Some(sha) => format!("  {sha} · {}c", c.chars),
                None => format!("  {}c · {}", c.chars, fmt_secs(app.delay_for(c.chars).as_secs())),
            };
            let l2 = Line::from(Span::styled(
                format!("{info} · {}", files.join(", ")),
                Style::new().fg(Color::DarkGray),
            ));
            ListItem::new(Text::from(vec![l1, l2]))
        })
        .collect();
    let list = List::new(items)
        .block(pane(format!(" Plan ({} chunks) ", app.plan.chunks.len()), app.focus == Focus::Plan))
        .highlight_style(Style::new().bg(Color::DarkGray));
    f.render_stateful_widget(list, right[0], &mut app.plan_state);

    // ── brouillon
    let (items, chars) = app.draft_items();
    let mut lines: Vec<Line> = items
        .iter()
        .map(|it| {
            Line::from(match &it.target {
                Target::Whole => format!("◆ {} (entier)", it.path),
                Target::Lines(v) => format!("◆ {} ({} lignes)", it.path, v.len()),
            })
        })
        .collect();
    if lines.is_empty() {
        lines.push(Line::from(Span::styled("vide", Style::new().fg(Color::DarkGray))));
    } else {
        lines.push(Line::from(Span::styled(
            format!("{chars} car. → délai {}", fmt_secs(app.delay_for(chars).as_secs())),
            Style::new().fg(Color::Cyan),
        )));
        lines.push(Line::from("c = créer le chunk"));
    }
    f.render_widget(
        Paragraph::new(lines).block(pane(" Sélection en cours ".into(), false)).wrap(Wrap { trim: true }),
        right[1],
    );

    // ── statut
    let run = if app.running {
        match (app.deadline, first_pending) {
            (Some((_, d)), Some(i)) => format!(
                "▶ Actif — #{} dans {}",
                i + 1,
                fmt_secs(d.saturating_duration_since(Instant::now()).as_secs())
            ),
            (_, None) => "▶ Actif — en attente de nouveaux chunks".into(),
            _ => "▶ Actif".into(),
        }
    } else {
        "⏸ En pause (r pour lancer)".into()
    };
    f.render_widget(
        Paragraph::new(vec![
            Line::from(vec![
                Span::styled(run, Style::new().fg(Color::Yellow).add_modifier(Modifier::BOLD)),
                Span::raw(format!(
                    "   |   {:.2} s/caractère (+/-)   min {}s  max {}s",
                    app.plan.secs_per_char, app.plan.min_delay, app.plan.max_delay
                )),
            ]),
            Line::from(app.status.clone()),
        ])
        .block(Block::bordered().border_style(Style::new().fg(Color::DarkGray))),
        rows[1],
    );

    let help = match app.focus {
        Focus::Files => "↑↓ choisir · Entrée/→ ouvrir · a fichier entier · Tab panneau",
        Focus::Code => "↑↓ PgUp/PgDn · v début/fin de plage · Espace ligne · a fichier entier · Échap annuler",
        Focus::Plan => "↑↓ · d supprimer · J/K réordonner",
    };
    f.render_widget(
        Paragraph::new(format!(
            "{help}  ║  c chunk · x vider · r lancer/pause · n commit maintenant · R rafraîchir · q quitter"
        ))
        .style(Style::new().fg(Color::DarkGray)),
        rows[2],
    );

    // ── saisie du message
    if let Mode::Message(text) = &app.mode {
        let area = centered(f.area(), 70, 7);
        f.render_widget(Clear, area);
        f.render_widget(
            Paragraph::new(vec![
                Line::from(format!("{text}█")),
                Line::from(""),
                Line::from(Span::styled(
                    format!("{chars} caractères · délai {}", fmt_secs(app.delay_for(chars).as_secs())),
                    Style::new().fg(Color::DarkGray),
                )),
            ])
            .wrap(Wrap { trim: false })
            .block(
                Block::bordered()
                    .title(" Message du commit (Entrée = valider, Échap = annuler) ")
                    .border_style(Style::new().fg(Color::Yellow)),
            ),
            area,
        );
    }
}

fn run(app: &mut App, term: &mut DefaultTerminal) -> Result<()> {
    while !app.quit {
        term.draw(|f| ui(f, app))?;
        if event::poll(Duration::from_millis(200))? {
            if let Event::Key(k) = event::read()? {
                if k.kind == KeyEventKind::Press {
                    app.on_key(k);
                }
            }
        }
        app.tick();
    }
    Ok(())
}

fn main() -> Result<()> {
    let path = std::env::args().nth(1).map(PathBuf::from).unwrap_or(std::env::current_dir()?);
    let git = Git::open(&path)?;
    let mut app = App::new(git)?;
    let mut terminal = ratatui::init();
    let res = run(&mut app, &mut terminal);
    ratatui::restore();
    app.save()?;
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sh(dir: &Path, args: &[&str]) -> String {
        let o = Command::new("git").arg("-C").arg(dir).args(args).output().unwrap();
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        String::from_utf8_lossy(&o.stdout).to_string()
    }

    #[test]
    fn partial_then_whole_commits() {
        let dir = std::env::temp_dir().join(format!("drip-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        sh(&dir, &["init", "-q"]);
        sh(&dir, &["config", "user.email", "t@t"]);
        sh(&dir, &["config", "user.name", "t"]);
        fs::write(dir.join("a.txt"), "1\n2\n3\n").unwrap();
        sh(&dir, &["add", "."]);
        sh(&dir, &["commit", "-qm", "init"]);
        // fichier final : modif ligne 2, ajout de lignes, + nouveau fichier
        fs::write(dir.join("a.txt"), "1\ntwo\n3\nfour\nfive\n").unwrap();
        fs::write(dir.join("b.txt"), "x\ny\n").unwrap();

        let git = Git::open(&dir).unwrap();
        let plan = Plan {
            base: git.head(),
            secs_per_char: 0.1,
            min_delay: 1.0,
            max_delay: 10.0,
            chunks: vec![
                Chunk { id: 1, message: "c1".into(), items: vec![Item { path: "a.txt".into(), target: Target::Lines(vec![1]) }], chars: 3, done: false, commit: None },
                Chunk { id: 2, message: "c2".into(), items: vec![Item { path: "a.txt".into(), target: Target::Lines(vec![3]) }, Item { path: "b.txt".into(), target: Target::Lines(vec![0]) }], chars: 3, done: false, commit: None },
                Chunk { id: 3, message: "c3".into(), items: vec![Item { path: "a.txt".into(), target: Target::Whole }, Item { path: "b.txt".into(), target: Target::Whole }], chars: 3, done: false, commit: None },
            ],
        };
        exec_chunk(&git, &plan, 0).unwrap();
        assert_eq!(sh(&dir, &["show", "HEAD:a.txt"]), "1\ntwo\n3\n");
        exec_chunk(&git, &plan, 1).unwrap();
        assert_eq!(sh(&dir, &["show", "HEAD:a.txt"]), "1\ntwo\n3\nfour\n");
        assert_eq!(sh(&dir, &["show", "HEAD:b.txt"]), "x\n");
        exec_chunk(&git, &plan, 2).unwrap();
        assert_eq!(sh(&dir, &["show", "HEAD:a.txt"]), "1\ntwo\n3\nfour\nfive\n");
        assert_eq!(sh(&dir, &["show", "HEAD:b.txt"]), "x\ny\n");
        assert_eq!(sh(&dir, &["status", "--porcelain"]), "");
        assert_eq!(sh(&dir, &["rev-list", "--count", "HEAD"]).trim(), "4");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn keeps_running_and_picks_up_new_chunks() {
        let dir = std::env::temp_dir().join(format!("drip-test2-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        sh(&dir, &["init", "-q"]);
        sh(&dir, &["config", "user.email", "t@t"]);
        sh(&dir, &["config", "user.name", "t"]);
        fs::write(dir.join("seed"), "s\n").unwrap();
        sh(&dir, &["add", "."]);
        sh(&dir, &["commit", "-qm", "init"]);
        fs::write(dir.join("a.txt"), "1\n2\n3\n").unwrap();

        let mut app = App::new(Git::open(&dir).unwrap()).unwrap();
        app.plan.secs_per_char = 0.0;
        app.plan.min_delay = 0.0;
        // arme sans aucun chunk : doit rester actif
        app.running = true;
        app.tick();
        assert!(app.running);
        // un chunk créé pendant que ça tourne est commité au tick suivant
        app.draft.insert("a.txt".into(), Sel { all: false, lines: [0usize, 1].into_iter().collect() });
        app.create_chunk("un".into());
        app.tick();
        assert!(app.plan.chunks[0].done, "{}", app.status);
        assert!(app.running);
        // et un second, créé après la fin du premier, aussi
        app.draft.insert("a.txt".into(), Sel { all: false, lines: [2usize].into_iter().collect() });
        app.create_chunk("deux".into());
        app.tick();
        assert!(app.plan.chunks[1].done, "{}", app.status);
        assert_eq!(sh(&dir, &["show", "HEAD:a.txt"]), "1\n2\n3\n");
        assert_eq!(sh(&dir, &["rev-list", "--count", "HEAD"]).trim(), "3");
        let _ = fs::remove_dir_all(&dir);
    }
}
