use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-env-changed=FATHOM_DIR");
    println!("cargo:rerun-if-env-changed=CC");

    if env::var_os("CARGO_FEATURE_SYZYGY").is_none() {
        return;
    }

    let manifest_dir =
        PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR not set"));
    let default_dir = manifest_dir.join("csrc").join("fathom");
    let fathom_dir = match env::var_os("FATHOM_DIR") {
        Some(dir) if !dir.is_empty() => PathBuf::from(dir),
        _ => default_dir.clone(),
    };

    let tbprobe_c = fathom_dir.join("tbprobe.c");
    if !tbprobe_c.is_file() {
        panic!(
            "feature `syzygy` requires Fathom C sources (`tbprobe.c`); \
             set FATHOM_DIR to a directory containing tbprobe.c or place it in {}",
            default_dir.display()
        );
    }

    println!("cargo:rerun-if-changed={}", tbprobe_c.display());

    let mut sources = vec![tbprobe_c];
    let tbchess_c = fathom_dir.join("tbchess.c");
    if tbchess_c.is_file() {
        let probe_src = fs::read_to_string(&sources[0])
            .unwrap_or_else(|err| panic!("failed to read {}: {err}", sources[0].display()));
        if !probe_src.contains("tbchess.c") {
            println!("cargo:rerun-if-changed={}", tbchess_c.display());
            sources.push(tbchess_c);
        }
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let shim_c = out_dir.join("finn_fathom_shim.c");
    fs::write(
        &shim_c,
        concat!(
            "#include <stdbool.h>\n",
            "#include <stdint.h>\n",
            "#include \"tbprobe.h\"\n",
            "unsigned finn_tb_probe_wdl(\n",
            "    uint64_t white, uint64_t black, uint64_t kings, uint64_t queens,\n",
            "    uint64_t rooks, uint64_t bishops, uint64_t knights, uint64_t pawns,\n",
            "    unsigned rule50, unsigned castling, unsigned ep, bool turn) {\n",
            "    return tb_probe_wdl(white, black, kings, queens, rooks, bishops, knights, pawns,\n",
            "                        rule50, castling, ep, turn);\n",
            "}\n",
            "unsigned finn_tb_probe_root(\n",
            "    uint64_t white, uint64_t black, uint64_t kings, uint64_t queens,\n",
            "    uint64_t rooks, uint64_t bishops, uint64_t knights, uint64_t pawns,\n",
            "    unsigned rule50, unsigned castling, unsigned ep, bool turn, unsigned *results) {\n",
            "    return tb_probe_root(white, black, kings, queens, rooks, bishops, knights, pawns,\n",
            "                         rule50, castling, ep, turn, results);\n",
            "}\n",
        ),
    )
    .unwrap_or_else(|err| panic!("failed to write {}: {err}", shim_c.display()));
    sources.push(shim_c);

    let cc = env::var("CC").unwrap_or_else(|_| String::from("cc"));
    let mut objects = Vec::with_capacity(sources.len());

    for src in &sources {
        let stem = src
            .file_stem()
            .and_then(|s| s.to_str())
            .expect("valid C source filename");
        let obj = out_dir.join(format!("{stem}.o"));
        let status = Command::new(&cc)
            .args(["-O3", "-std=c11", "-c"])
            .arg("-I")
            .arg(&fathom_dir)
            .arg(src)
            .arg("-o")
            .arg(&obj)
            .status()
            .unwrap_or_else(|err| panic!("failed to invoke C compiler `{cc}`: {err}"));
        assert!(
            status.success(),
            "C compiler `{cc}` failed compiling {}",
            src.display()
        );
        objects.push(obj);
    }

    let archive = out_dir.join("libfathom.a");
    if archive.exists() {
        fs::remove_file(&archive)
            .unwrap_or_else(|err| panic!("failed to remove stale {}: {err}", archive.display()));
    }
    let status = Command::new("ar")
        .arg("rcs")
        .arg(&archive)
        .args(&objects)
        .status()
        .unwrap_or_else(|err| panic!("failed to invoke `ar`: {err}"));
    assert!(
        status.success(),
        "`ar` failed creating {}",
        archive.display()
    );

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=fathom");
}
