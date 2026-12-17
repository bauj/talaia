//! `.root` files exported with ROOT itself (design note 2026-11-25, viewer): the PyROOT
//! exporter (`tools/root-export/export.py`, embedded here) run as a child process, its
//! `.talaia.json` kept in the cache directory so that a second open of the same file
//! does not run ROOT again.
//!
//! ROOT is found through `TALAIA_ROOT` (its `thisroot.sh`, or the install directory
//! holding `bin/thisroot.sh`), else a `python3` on `PATH` that can `import ROOT`.

use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

use crate::store::Store;

/// The exporter, as in the repository.
pub const SCRIPT: &str = include_str!("../../../tools/root-export/export.py");

/// Arguments every export is run with: unsupported shapes are drawn as problems, not
/// refused.
const ARGS: &[&str] = &["--allow-unsupported"];

/// How ROOT is run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Root {
    /// `source thisroot.sh`, then `python3`.
    ThisRoot(PathBuf),
    /// This Python imports ROOT as it is.
    Python(PathBuf),
}

/// ROOT as the environment gives it: `TALAIA_ROOT`, else `python3`.
pub fn find_root() -> Result<Root, String> {
    find_root_with(std::env::var_os("TALAIA_ROOT"), Path::new("python3"))
}

/// Clear `PYTHON*` environment variables on `cmd`, optionally keeping `PYTHONPATH`
/// (needed when running a `python3` whose caller already sourced `thisroot.sh`).
/// `-I` cannot be used because it ignores `PYTHONPATH`, which `thisroot.sh` sets for
/// PyROOT; `-P` fails on Python < 3.11 (`Unknown option: -P`), so we pass `-s` and
/// `PYTHONSAFEPATH=1` (which Python 3.11+ honours and older Python ignores, while
/// `export.py` drops `sys.path[0]` itself), plus this cleanup and `current_dir` set
/// to the exports dir.
fn strip_python_env(cmd: &mut Command, keep_pythonpath: bool) {
    for (k, _) in std::env::vars_os() {
        let name = k.to_string_lossy();
        if name.starts_with("PYTHON") && !(keep_pythonpath && name == "PYTHONPATH") {
            cmd.env_remove(&k);
        }
    }
}

/// [`find_root`] with `TALAIA_ROOT`'s value and the Python to try given.
pub fn find_root_with(talaia_root: Option<OsString>, python: &Path) -> Result<Root, String> {
    if let Some(v) = talaia_root.filter(|v| !v.is_empty()) {
        let p = PathBuf::from(&v);
        if p.is_file() {
            return Ok(Root::ThisRoot(p));
        }
        let sh = p.join("bin").join("thisroot.sh");
        if sh.is_file() {
            return Ok(Root::ThisRoot(sh));
        }
        return Err(format!(
            "TALAIA_ROOT={}: neither ROOT's thisroot.sh nor a directory holding \
             bin/thisroot.sh",
            p.display()
        ));
    }
    let mut cmd = Command::new(python);
    strip_python_env(&mut cmd, true);
    let ok = cmd
        .env("PYTHONSAFEPATH", "1")
        .args([
            "-s",
            "-c",
            "import sys; sys.path = [p for p in sys.path if p]; import ROOT",
        ])
        .current_dir(std::env::temp_dir())
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success());
    if ok {
        return Ok(Root::Python(python.to_path_buf()));
    }
    Err(format!(
        "ROOT is needed to read .root files: set TALAIA_ROOT to ROOT's thisroot.sh (or its \
         install directory), or run from a shell where `{} -c \"import ROOT\"` works",
        python.display()
    ))
}

/// An export ready to read.
pub struct Exported {
    path: PathBuf,
    /// Read from the cache: ROOT was not run.
    pub reused: bool,
    /// A temporary file (no cache), deleted when this is dropped.
    temporary: bool,
}

impl Exported {
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for Exported {
    fn drop(&mut self) {
        if self.temporary {
            let _ = fs::remove_file(&self.path);
        }
    }
}

/// The name of the export of a `.root` file whose bytes are `input`.
fn export_name(input: &[u8]) -> String {
    let mut h = blake3::Hasher::new();
    h.update(SCRIPT.as_bytes());
    for a in ARGS {
        h.update(a.as_bytes());
        h.update(b"\0");
    }
    h.update_rayon(input);
    format!("{}.talaia.json", h.finalize().to_hex())
}

/// Export the `.root` file at `input` with ROOT, into `store`'s `exports/` directory
/// (reused when there), or a temporary file without a cache. `cancelled` is asked
/// while ROOT runs; when it says so the child is killed.
pub fn export(input: &Path, store: &Store, cancelled: &dyn Fn() -> bool) -> Result<Exported, String> {
    let bytes = fs::read(input).map_err(|e| format!("{}: {e}", input.display()))?;
    let name = export_name(&bytes);
    drop(bytes);
    let (dir, temporary) = match store.dir() {
        Some(d) => (d.join(EXPORTS), false),
        None => (std::env::temp_dir(), true),
    };
    let out = if temporary {
        dir.join(format!("talaia-{}-{name}", std::process::id()))
    } else {
        dir.join(&name)
    };
    if !temporary && out.is_file() {
        // Most recently used: kept longest.
        if let Ok(f) = fs::File::options().write(true).open(&out) {
            let _ = f.set_modified(std::time::SystemTime::now());
        }
        return Ok(Exported {
            path: out,
            reused: true,
            temporary: false,
        });
    }
    let root = find_root()?;
    fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let script = dir.join(format!("export-{}.py", &blake3::hash(SCRIPT.as_bytes()).to_hex()[..16]));
    if !script.is_file() {
        let tmp = script.with_extension(format!("py.{}.tmp", std::process::id()));
        fs::write(&tmp, SCRIPT)
            .and_then(|_| fs::rename(&tmp, &script))
            .map_err(|e| format!("{}: {e}", script.display()))?;
    }
    let partial = out.with_extension(format!("{}.tmp", std::process::id()));
    let result = run(&root, &dir, &script, input, &partial, cancelled);
    if let Err(e) = result {
        let _ = fs::remove_file(&partial);
        return Err(e);
    }
    fs::rename(&partial, &out).map_err(|e| format!("{}: {e}", out.display()))?;
    if !temporary {
        store.trim();
    }
    Ok(Exported {
        path: out,
        reused: false,
        temporary,
    })
}

/// The directory of exports under the cache directory.
pub const EXPORTS: &str = "exports";

fn abs(p: &Path) -> PathBuf {
    std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf())
}

fn run(
    root: &Root,
    work_dir: &Path,
    script: &Path,
    input: &Path,
    out: &Path,
    cancelled: &dyn Fn() -> bool,
) -> Result<(), String> {
    let script = abs(script);
    let input = abs(input);
    let out = abs(out);
    let mut cmd = match root {
        Root::ThisRoot(sh) => {
            let mut c = Command::new("bash");
            strip_python_env(&mut c, false);
            c.arg("-c")
                .arg(
                    r#"source "$1" >/dev/null 2>&1 || exit 97; shift; PYTHONSAFEPATH=1 exec python3 -s "$@""#,
                )
                .arg("talaia-export")
                .arg(abs(sh));
            c
        }
        Root::Python(py) => {
            let mut c = Command::new(py);
            strip_python_env(&mut c, true);
            c.env("PYTHONSAFEPATH", "1").arg("-s");
            c
        }
    };
    cmd.current_dir(work_dir)
        .arg(&script)
        .arg(&input)
        .arg("-o")
        .arg(&out)
        .args(ARGS);
    let mut child = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("cannot run ROOT's exporter: {e}"))?;
    // Read stderr on a thread so a chatty child never blocks on a full pipe.
    let mut stderr = child.stderr.take().expect("piped");
    let errors = std::thread::spawn(move || {
        let mut s = String::new();
        let _ = std::io::Read::read_to_string(&mut stderr, &mut s);
        s
    });
    let status = loop {
        if cancelled() {
            let _ = child.kill();
            let _ = child.wait();
            return Err("cancelled".into());
        }
        match child.try_wait() {
            Ok(Some(s)) => break s,
            Ok(None) => std::thread::sleep(Duration::from_millis(50)),
            Err(e) => return Err(format!("ROOT's exporter: {e}")),
        }
    };
    let errors = errors.join().unwrap_or_default();
    if status.success() && out.is_file() {
        return Ok(());
    }
    if status.code() == Some(97)
        && let Root::ThisRoot(sh) = root
    {
        return Err(format!("source {} failed", sh.display()));
    }
    let tail: Vec<&str> = errors.lines().rev().take(12).collect();
    let tail: Vec<&str> = tail.into_iter().rev().collect();
    Err(format!(
        "ROOT's exporter failed on {} ({status}):\n{}",
        input.display(),
        tail.join("\n")
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("talaia-root-export-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn talaia_root_takes_the_script_or_the_install_directory() {
        let d = scratch("find");
        let sh = d.join("bin").join("thisroot.sh");
        fs::create_dir_all(sh.parent().unwrap()).unwrap();
        fs::write(&sh, "").unwrap();
        let none = Path::new("/nonexistent/python3");
        assert_eq!(
            find_root_with(Some(sh.clone().into()), none),
            Ok(Root::ThisRoot(sh.clone()))
        );
        assert_eq!(
            find_root_with(Some(d.clone().into()), none),
            Ok(Root::ThisRoot(sh))
        );
        let e = find_root_with(Some(d.join("nothing").into()), none).unwrap_err();
        assert!(e.contains("TALAIA_ROOT="), "{e}");
        let _ = fs::remove_dir_all(&d);
    }

    #[cfg(unix)]
    #[test]
    fn without_talaia_root_a_python_that_imports_root_is_used() {
        use std::os::unix::fs::PermissionsExt;
        let d = scratch("python");
        let fake = |name: &str, code: i32| {
            let p = d.join(name);
            fs::write(&p, format!("#!/bin/sh\nexit {code}\n")).unwrap();
            fs::set_permissions(&p, fs::Permissions::from_mode(0o755)).unwrap();
            p
        };
        let yes = fake("yes-root", 0);
        let no = fake("no-root", 1);
        assert_eq!(find_root_with(None, &yes), Ok(Root::Python(yes.clone())));
        let e = find_root_with(None, &no).unwrap_err();
        assert!(e.contains("TALAIA_ROOT"), "{e}");
        let _ = fs::remove_dir_all(&d);
    }

    #[cfg(unix)]
    #[test]
    fn a_failing_exporter_reports_its_errors_and_leaves_nothing() {
        use std::os::unix::fs::PermissionsExt;
        let d = scratch("fail");
        let py = d.join("python3");
        fs::write(&py, "#!/bin/sh\necho 'Error in <TFile>: no such file' >&2\nexit 2\n").unwrap();
        fs::set_permissions(&py, fs::Permissions::from_mode(0o755)).unwrap();
        let out = d.join("out.talaia.json");
        let e = run(
            &Root::Python(py),
            &d,
            Path::new("export.py"),
            Path::new("x.root"),
            &out,
            &|| false,
        )
        .unwrap_err();
        assert!(e.contains("no such file"), "{e}");
        assert!(!out.exists());
        let _ = fs::remove_dir_all(&d);
    }

    #[cfg(unix)]
    #[test]
    fn python_runs_isolated_from_cwd_script_and_input_dirs() {
        let d = scratch("isolated");
        let work_dir = d.join("exports");
        let input_dir = d.join("input");
        let script_dir = d.join("scripts");
        let root_lib = d.join("root_lib");
        for p in [&work_dir, &input_dir, &script_dir, &root_lib] {
            fs::create_dir_all(p).unwrap();
        }
        // Plant shadowing `json.py` in every directory that must NOT be on sys.path.
        for p in [&work_dir, &input_dir, &script_dir] {
            fs::write(p.join("json.py"), "raise SystemExit('poisoned import')\n").unwrap();
        }
        // Fake ROOT module that only works when thisroot.sh sets PYTHONPATH.
        fs::write(root_lib.join("fake_root_mod.py"), "OK = True\n").unwrap();
        let thisroot = d.join("thisroot.sh");
        fs::write(
            &thisroot,
            format!("export PYTHONPATH=\"{}\"\n", root_lib.display()),
        )
        .unwrap();
        let input = input_dir.join("geom.root");
        fs::write(&input, b"").unwrap();
        let script = script_dir.join("check_iso.py");
        fs::write(
            &script,
            r#"import json, os, sys
assert sys.flags.no_user_site == 1, f"no_user_site={sys.flags.no_user_site}"
assert sys.flags.safe_path == 1, f"safe_path={sys.flags.safe_path}"
assert "" not in sys.path, f"cwd in sys.path: {sys.path}"
assert os.path.dirname(os.path.abspath(__file__)) not in sys.path, sys.path
import fake_root_mod
assert fake_root_mod.OK
out = sys.argv[sys.argv.index("-o") + 1]
with open(out, "w") as f:
    json.dump({"cwd": os.getcwd()}, f)
"#,
        )
        .unwrap();
        let out = work_dir.join("out.talaia.json");
        run(
            &Root::ThisRoot(thisroot),
            &work_dir,
            &script,
            &input,
            &out,
            &|| false,
        )
        .unwrap();
        let body = fs::read_to_string(&out).unwrap();
        assert!(
            body.contains(work_dir.to_str().unwrap()),
            "expected cwd in work_dir, got {body}"
        );
        let _ = fs::remove_dir_all(&d);
    }

    #[cfg(unix)]
    #[test]
    fn works_with_python_older_than_3_11_without_dash_p() {
        use std::os::unix::fs::PermissionsExt;
        let d = scratch("py310");
        let bin = d.join("bin");
        fs::create_dir_all(&bin).unwrap();
        let py = bin.join("python3");
        // Reject `-P` just like Python < 3.11 does, require `PYTHONSAFEPATH=1`, and
        // write the requested `-o` file when run as the exporter.
        fs::write(
            &py,
            r#"#!/bin/sh
for a in "$@"; do
    if [ "$a" = "-P" ]; then
        echo "Unknown option: -P" >&2
        exit 2
    fi
done
if [ "$PYTHONSAFEPATH" != "1" ]; then
    echo "missing PYTHONSAFEPATH=1" >&2
    exit 3
fi
out=""
while [ $# -gt 0 ]; do
    if [ "$1" = "-o" ]; then
        out="$2"
        shift 2
        continue
    fi
    shift
done
if [ -n "$out" ]; then
    printf '{}' > "$out"
fi
exit 0
"#,
        )
        .unwrap();
        fs::set_permissions(&py, fs::Permissions::from_mode(0o755)).unwrap();

        assert_eq!(find_root_with(None, &py), Ok(Root::Python(py.clone())));

        let out_py = d.join("out_py.talaia.json");
        run(
            &Root::Python(py),
            &d,
            Path::new("export.py"),
            Path::new("x.root"),
            &out_py,
            &|| false,
        )
        .unwrap();
        assert!(out_py.is_file());

        let thisroot = d.join("thisroot.sh");
        fs::write(&thisroot, format!("export PATH=\"{}:$PATH\"\n", bin.display())).unwrap();
        let out_sh = d.join("out_sh.talaia.json");
        run(
            &Root::ThisRoot(thisroot),
            &d,
            Path::new("export.py"),
            Path::new("x.root"),
            &out_sh,
            &|| false,
        )
        .unwrap();
        assert!(out_sh.is_file());

        let _ = fs::remove_dir_all(&d);
    }

    /// A real export, only with `TALAIA_ROOT` set and a `.root` file in
    /// `TALAIA_TEST_ROOT_FILE`: the same geometry as the reader builds from an export
    /// run by hand is checked by the viewer's tests; here, that it runs and is reused.
    #[test]
    fn real_export_is_cached() {
        let (Some(_), Some(file)) = (
            std::env::var_os("TALAIA_ROOT"),
            std::env::var_os("TALAIA_TEST_ROOT_FILE"),
        ) else {
            eprintln!("skipped: set TALAIA_ROOT and TALAIA_TEST_ROOT_FILE");
            return;
        };
        let d = scratch("real");
        let store = Store::at(&d, 1 << 30);
        let a = export(Path::new(&file), &store, &|| false).unwrap();
        assert!(!a.reused);
        let b = export(Path::new(&file), &store, &|| false).unwrap();
        assert!(b.reused);
        assert_eq!(a.path(), b.path());
        let _ = fs::remove_dir_all(&d);
    }
}
