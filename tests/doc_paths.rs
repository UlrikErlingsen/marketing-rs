// SPDX-License-Identifier: MIT OR Apache-2.0
// Check inline code in the guides and Rust documentation. Rustdoc checks
// intra-doc links and compiles examples. This scanner checks the prose
// outside fenced examples, including unlinked, qualified names.
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Default, Debug)]
struct Container {
    is_pub: bool,
    members: BTreeSet<String>,
    pub_members: BTreeSet<String>,
}

#[derive(Default, Debug)]
struct Module {
    is_pub: bool,
    children: BTreeMap<String, String>, // name -> full mod path
    pub_children: BTreeSet<String>,
    items: BTreeSet<String>, // fn/const/type/mod
    pub_items: BTreeSet<String>,
    reexports: BTreeMap<String, String>, // alias -> target path (crate-normalized)
    pub_reexports: BTreeMap<String, String>,
    containers: BTreeMap<String, Container>, // Type -> members
}

#[derive(Default, Debug)]
struct CrateIndex {
    modules: BTreeMap<String, Module>, // "" for crate root, "bgbb", "bgbb::limits", ...
}

fn strip_comments_preserving_strings(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0;
    let mut block_depth = 0usize;
    let mut in_str = false;
    let mut raw_hashes: Option<usize> = None;

    while i < bytes.len() {
        if block_depth > 0 {
            if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                block_depth += 1;
                i += 2;
                continue;
            }
            if i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                block_depth -= 1;
                i += 2;
                if block_depth == 0 {
                    out.push(' ');
                }
                continue;
            }
            if bytes[i] == b'\n' {
                out.push('\n');
            }
            i += 1;
            continue;
        }
        if let Some(h) = raw_hashes {
            if bytes[i] == b'"' {
                let mut ok = true;
                for k in 0..h {
                    if i + 1 + k >= bytes.len() || bytes[i + 1 + k] != b'#' {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    out.push('"');
                    for _ in 0..h {
                        out.push('#');
                    }
                    i += 1 + h;
                    raw_hashes = None;
                    continue;
                }
            }
            out.push(bytes[i] as char);
            i += 1;
            continue;
        }
        if in_str {
            if bytes[i] == b'\\' && i + 1 < bytes.len() {
                out.push(bytes[i] as char);
                out.push(bytes[i + 1] as char);
                i += 2;
                continue;
            }
            if bytes[i] == b'"' {
                in_str = false;
            }
            out.push(bytes[i] as char);
            i += 1;
            continue;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            block_depth = 1;
            i += 2;
            continue;
        }
        if bytes[i] == b'r' {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j] == b'#' {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'"' && j > i + 1 {
                raw_hashes = Some(j - (i + 1));
                for &b in &bytes[i..=j] {
                    out.push(b as char);
                }
                i = j + 1;
                continue;
            }
        }
        if bytes[i] == b'"' {
            in_str = true;
        }
        out.push(bytes[i] as char);
        i += 1;
    }
    out
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Tok {
    Ident(String),
    Punct(char),
    ColonColon,
    Brace(Vec<Tok>),
    Paren(Vec<Tok>),
    Bracket(Vec<Tok>),
    Other,
}

fn tokenize(src: &str) -> Vec<Tok> {
    fn parse_group(bytes: &[u8], i: &mut usize, close: Option<u8>) -> Vec<Tok> {
        let mut out = Vec::new();
        while *i < bytes.len() {
            let b = bytes[*i];
            if Some(b) == close {
                *i += 1;
                return out;
            }
            if b.is_ascii_whitespace() {
                *i += 1;
                continue;
            }
            if b == b'"' {
                *i += 1;
                while *i < bytes.len() {
                    if bytes[*i] == b'\\' && *i + 1 < bytes.len() {
                        *i += 2;
                    } else if bytes[*i] == b'"' {
                        *i += 1;
                        break;
                    } else {
                        *i += 1;
                    }
                }
                out.push(Tok::Other);
                continue;
            }
            if b == b'\'' {
                *i += 1;
                // distinguish lifetime `'a` / `'static` vs char `'x'`
                let start = *i;
                if *i < bytes.len() && (bytes[*i].is_ascii_alphabetic() || bytes[*i] == b'_') {
                    let mut j = *i + 1;
                    while j < bytes.len() && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_')
                    {
                        j += 1;
                    }
                    if j < bytes.len() && bytes[j] == b'\'' {
                        *i = j + 1;
                        out.push(Tok::Other);
                        continue;
                    }
                    *i = j;
                    out.push(Tok::Other);
                    continue;
                }
                if *i < bytes.len() && bytes[*i] == b'\\' && *i + 2 < bytes.len() {
                    *i += 2;
                }
                while *i < bytes.len() && *i - start < 4 {
                    if bytes[*i] == b'\'' {
                        *i += 1;
                        break;
                    }
                    *i += 1;
                }
                out.push(Tok::Other);
                continue;
            }
            if b == b'{' {
                *i += 1;
                out.push(Tok::Brace(parse_group(bytes, i, Some(b'}'))));
                continue;
            }
            if b == b'(' {
                *i += 1;
                out.push(Tok::Paren(parse_group(bytes, i, Some(b')'))));
                continue;
            }
            if b == b'[' {
                *i += 1;
                out.push(Tok::Bracket(parse_group(bytes, i, Some(b']'))));
                continue;
            }
            if b == b':' && *i + 1 < bytes.len() && bytes[*i + 1] == b':' {
                *i += 2;
                out.push(Tok::ColonColon);
                continue;
            }
            if b.is_ascii_alphabetic() || b == b'_' {
                let start = *i;
                *i += 1;
                while *i < bytes.len() && (bytes[*i].is_ascii_alphanumeric() || bytes[*i] == b'_') {
                    *i += 1;
                }
                out.push(Tok::Ident(
                    String::from_utf8_lossy(&bytes[start..*i]).into_owned(),
                ));
                continue;
            }
            if b.is_ascii_digit() {
                while *i < bytes.len()
                    && (bytes[*i].is_ascii_alphanumeric() || bytes[*i] == b'_' || bytes[*i] == b'.')
                {
                    *i += 1;
                }
                out.push(Tok::Other);
                continue;
            }
            *i += 1;
            out.push(Tok::Punct(b as char));
        }
        out
    }

    let cleaned = strip_comments_preserving_strings(src);
    let mut i = 0;
    parse_group(cleaned.as_bytes(), &mut i, None)
}

fn expand_use_tree(prefix: &str, toks: &[Tok], out: &mut Vec<(String, String)>) {
    // Split on top-level commas
    let mut parts: Vec<&[Tok]> = Vec::new();
    let mut start = 0;
    for (idx, t) in toks.iter().enumerate() {
        if matches!(t, Tok::Punct(',')) {
            parts.push(&toks[start..idx]);
            start = idx + 1;
        }
    }
    parts.push(&toks[start..]);

    for part in parts {
        if part.is_empty() {
            continue;
        }
        let mut cur_path = prefix.to_string();
        let mut k = 0;
        while k < part.len() {
            match &part[k] {
                Tok::Ident(id) => {
                    if cur_path.is_empty() {
                        cur_path = id.clone();
                    } else {
                        cur_path.push_str("::");
                        cur_path.push_str(id);
                    }
                    k += 1;
                }
                Tok::ColonColon => {
                    k += 1;
                }
                Tok::Brace(inner) => {
                    expand_use_tree(&cur_path, inner, out);
                    k += 1;
                    break;
                }
                Tok::Punct('*') => {
                    out.push(("*".to_string(), cur_path.clone()));
                    k += 1;
                    break;
                }
                Tok::Punct(';') => break,
                _ => break,
            }
            if k < part.len() && matches!(&part[k], Tok::Ident(kw) if kw == "as") {
                if let Some(Tok::Ident(alias)) = part.get(k + 1) {
                    out.push((alias.clone(), cur_path.clone()));
                }
                return;
            }
        }
        if k == part.len()
            && let Some(last) = cur_path.rsplit("::").next()
        {
            if last == "self" {
                let base = cur_path.strip_suffix("::self").unwrap_or(&cur_path);
                if let Some(alias) = base.rsplit("::").next() {
                    out.push((alias.to_string(), base.to_string()));
                }
            } else {
                out.push((last.to_string(), cur_path));
            }
        }
    }
}

fn normalize_path(mod_path: &str, raw: &str) -> String {
    if let Some(rest) = raw.strip_prefix("crate::") {
        rest.to_string()
    } else if let Some(rest) = raw.strip_prefix("self::") {
        if mod_path.is_empty() {
            rest.to_string()
        } else {
            format!("{mod_path}::{rest}")
        }
    } else if raw.starts_with("super::") {
        let mut base_parts: Vec<&str> = if mod_path.is_empty() {
            Vec::new()
        } else {
            mod_path.split("::").collect()
        };
        let mut r = raw;
        while let Some(next) = r.strip_prefix("super::") {
            base_parts.pop();
            r = next;
        }
        if base_parts.is_empty() {
            r.to_string()
        } else {
            format!("{}::{r}", base_parts.join("::"))
        }
    } else if mod_path.is_empty() {
        raw.to_string()
    } else {
        format!("{mod_path}::{raw}")
    }
}

fn test_only(attr: &[Tok]) -> bool {
    match attr {
        [Tok::Ident(name)] => name == "test",
        [Tok::Ident(cfg), Tok::Paren(condition)] if cfg == "cfg" => match condition.as_slice() {
            [Tok::Ident(name)] => name == "test",
            [Tok::Ident(all), Tok::Paren(args)] if all == "all" => args
                .iter()
                .any(|arg| matches!(arg, Tok::Ident(t) if t == "test")),
            _ => false,
        },
        _ => false,
    }
}

fn impl_target(header: &[Tok]) -> (Option<String>, bool) {
    let mut type_name: Option<String> = None;
    let mut has_for = false;
    let mut depth = 0usize;
    for (hi, ht) in header.iter().enumerate() {
        match ht {
            Tok::Punct('<') => depth += 1,
            Tok::Punct('>') if depth > 0 => depth -= 1,
            Tok::Ident(id) if depth == 0 && id == "where" => break,
            Tok::Ident(id) if depth == 0 && id == "for" => {
                has_for = true;
                type_name = None;
            }
            Tok::Ident(id)
                if depth == 0 && !matches!(header.get(hi + 1), Some(Tok::ColonColon)) =>
            {
                type_name = Some(id.clone());
            }
            _ => {}
        }
    }
    (type_name, has_for)
}

fn parse_module_file(index: &mut CrateIndex, mod_path: &str, file_path: &Path, is_pub_mod: bool) {
    let src = fs::read_to_string(file_path).expect("read module source");
    let toks = tokenize(&src);
    let mod_dir = file_path.parent().unwrap();
    let mod_stem = file_path.file_stem().unwrap().to_str().unwrap();

    index
        .modules
        .entry(mod_path.to_string())
        .or_default()
        .is_pub |= is_pub_mod;

    let mut submods_to_parse: Vec<(String, PathBuf, bool)> = Vec::new();
    let mut i = 0;

    while i < toks.len() {
        // Skip #[cfg(test)] or #[test] items
        if matches!(toks[i], Tok::Punct('#')) {
            if let Some(Tok::Bracket(attr)) = toks.get(i + 1)
                && test_only(attr)
            {
                i += 2;
                // Advance past attributes and the next item
                while i < toks.len() {
                    if matches!(toks[i], Tok::Punct('#')) {
                        i += 2;
                        continue;
                    }
                    if matches!(toks[i], Tok::Brace(_)) {
                        i += 1;
                        break;
                    }
                    if matches!(toks[i], Tok::Punct(';')) {
                        i += 1;
                        break;
                    }
                    i += 1;
                }
                continue;
            }
            i += 1;
            continue;
        }

        // Visibility prefix
        let mut is_pub = false;
        let mut is_pub_crate = false;
        let item_start = i;
        if matches!(&toks[i], Tok::Ident(v) if v == "pub") {
            if let Some(Tok::Paren(scope)) = toks.get(i + 1) {
                if matches!(scope.as_slice(), [Tok::Ident(s)] if s == "crate" || s == "super" || s == "in")
                {
                    is_pub_crate = true;
                    i += 2;
                } else {
                    is_pub = true;
                    i += 2;
                }
            } else {
                is_pub = true;
                i += 1;
            }
        }
        let _ = item_start;
        let vis_pub = is_pub && !is_pub_crate;

        if i >= toks.len() {
            break;
        }

        match &toks[i] {
            Tok::Ident(kw) if kw == "mod" => {
                if let Some(Tok::Ident(name)) = toks.get(i + 1) {
                    let child_path = if mod_path.is_empty() {
                        name.clone()
                    } else {
                        format!("{mod_path}::{name}")
                    };
                    let m = index.modules.entry(mod_path.to_string()).or_default();
                    m.items.insert(name.clone());
                    m.children.insert(name.clone(), child_path.clone());
                    if vis_pub {
                        m.pub_items.insert(name.clone());
                        m.pub_children.insert(name.clone());
                    }
                    if matches!(toks.get(i + 2), Some(Tok::Punct(';'))) {
                        // Look for file
                        let candidate_dir = if mod_path.is_empty() || mod_stem == "mod" {
                            mod_dir.to_path_buf()
                        } else {
                            mod_dir.join(mod_stem)
                        };
                        let f1 = candidate_dir.join(format!("{name}.rs"));
                        let f2 = candidate_dir.join(name).join("mod.rs");
                        let child_file = if f1.exists() { f1 } else { f2 };
                        if child_file.exists() {
                            submods_to_parse.push((child_path, child_file, is_pub_mod && vis_pub));
                        }
                        i += 3;
                        continue;
                    } else if let Some(Tok::Brace(inner)) = toks.get(i + 2) {
                        parse_inline_module(index, &child_path, inner, is_pub_mod && vis_pub);
                        i += 3;
                        continue;
                    }
                }
            }
            Tok::Ident(kw) if kw == "use" => {
                let mut end = i + 1;
                while end < toks.len() && !matches!(toks[end], Tok::Punct(';')) {
                    end += 1;
                }
                let mut entries = Vec::new();
                expand_use_tree("", &toks[i + 1..end], &mut entries);
                let m = index.modules.entry(mod_path.to_string()).or_default();
                for (alias, raw_target) in entries {
                    let norm = normalize_path(mod_path, &raw_target);
                    if alias == "*" {
                        m.reexports.insert(format!("*{norm}"), norm.clone());
                        if vis_pub {
                            m.pub_reexports.insert(format!("*{norm}"), norm);
                        }
                    } else {
                        m.items.insert(alias.clone());
                        m.reexports.insert(alias.clone(), norm.clone());
                        if vis_pub {
                            m.pub_items.insert(alias.clone());
                            m.pub_reexports.insert(alias, norm);
                        }
                    }
                }
                i = end + 1;
                continue;
            }
            Tok::Ident(kw) if matches!(kw.as_str(), "fn" | "const" | "static" | "type") => {
                // watch out for `const unsafe fn` or `async fn`
                let name_idx = if kw == "const"
                    && matches!(toks.get(i + 1), Some(Tok::Ident(x)) if x == "fn")
                {
                    i + 2
                } else {
                    i + 1
                };
                if let Some(Tok::Ident(name)) = toks.get(name_idx) {
                    let m = index.modules.entry(mod_path.to_string()).or_default();
                    m.items.insert(name.clone());
                    if vis_pub {
                        m.pub_items.insert(name.clone());
                    }
                }
                while i < toks.len() && !matches!(toks[i], Tok::Punct(';') | Tok::Brace(_)) {
                    i += 1;
                }
                i += 1;
                continue;
            }
            Tok::Ident(kw) if kw == "struct" => {
                if let Some(Tok::Ident(name)) = toks.get(i + 1) {
                    let m = index.modules.entry(mod_path.to_string()).or_default();
                    m.items.insert(name.clone());
                    if vis_pub {
                        m.pub_items.insert(name.clone());
                    }
                    let c = m.containers.entry(name.clone()).or_default();
                    c.is_pub |= vis_pub;
                    let mut j = i + 2;
                    while j < toks.len() && !matches!(toks[j], Tok::Brace(_) | Tok::Punct(';')) {
                        j += 1;
                    }
                    if let Some(Tok::Brace(fields)) = toks.get(j) {
                        parse_struct_fields(fields, c);
                        i = j + 1;
                        continue;
                    }
                    i = j + 1;
                    continue;
                }
            }
            Tok::Ident(kw) if kw == "enum" => {
                if let Some(Tok::Ident(name)) = toks.get(i + 1) {
                    let m = index.modules.entry(mod_path.to_string()).or_default();
                    m.items.insert(name.clone());
                    if vis_pub {
                        m.pub_items.insert(name.clone());
                    }
                    let c = m.containers.entry(name.clone()).or_default();
                    c.is_pub |= vis_pub;
                    let mut j = i + 2;
                    while j < toks.len() && !matches!(toks[j], Tok::Brace(_)) {
                        j += 1;
                    }
                    if let Some(Tok::Brace(variants)) = toks.get(j) {
                        parse_enum_variants(variants, vis_pub, c);
                        i = j + 1;
                        continue;
                    }
                }
            }
            Tok::Ident(kw) if kw == "trait" => {
                if let Some(Tok::Ident(name)) = toks.get(i + 1) {
                    let m = index.modules.entry(mod_path.to_string()).or_default();
                    m.items.insert(name.clone());
                    if vis_pub {
                        m.pub_items.insert(name.clone());
                    }
                    let c = m.containers.entry(name.clone()).or_default();
                    c.is_pub |= vis_pub;
                }
                while i < toks.len() && !matches!(toks[i], Tok::Brace(_)) {
                    i += 1;
                }
                i += 1;
                continue;
            }
            Tok::Ident(kw) if kw == "impl" => {
                let mut j = i + 1;
                // Find the Brace of the impl block
                while j < toks.len() && !matches!(toks[j], Tok::Brace(_)) {
                    j += 1;
                }
                let (type_name, has_for) = impl_target(&toks[i + 1..j]);
                if let (Some(tname), Some(Tok::Brace(body))) = (type_name, toks.get(j)) {
                    let m = index.modules.entry(mod_path.to_string()).or_default();
                    let c = m.containers.entry(tname).or_default();
                    parse_impl_members(body, has_for, c);
                }
                i = j + 1;
                continue;
            }
            _ => {}
        }
        i += 1;
    }

    for (child_mod, child_file, child_pub) in submods_to_parse {
        parse_module_file(index, &child_mod, &child_file, child_pub);
    }
}

fn parse_inline_module(index: &mut CrateIndex, mod_path: &str, toks: &[Tok], is_pub_mod: bool) {
    let mut temp_idx = CrateIndex::default();
    temp_idx
        .modules
        .entry(mod_path.to_string())
        .or_default()
        .is_pub = is_pub_mod;
    let m = index.modules.entry(mod_path.to_string()).or_default();
    m.is_pub |= is_pub_mod;
    let mut i = 0;
    while i < toks.len() {
        let mut is_pub = false;
        let mut is_pub_crate = false;
        if matches!(&toks[i], Tok::Ident(v) if v == "pub") {
            if let Some(Tok::Paren(scope)) = toks.get(i + 1) {
                if matches!(scope.as_slice(), [Tok::Ident(s)] if s == "crate" || s == "super" || s == "in")
                {
                    is_pub_crate = true;
                } else {
                    is_pub = true;
                }
                i += 2;
            } else {
                is_pub = true;
                i += 1;
            }
        }
        let vis_pub = is_pub && !is_pub_crate;
        if i >= toks.len() {
            break;
        }
        if let Tok::Ident(kw) = &toks[i]
            && matches!(
                kw.as_str(),
                "fn" | "const" | "static" | "type" | "struct" | "enum" | "trait"
            )
            && let Some(Tok::Ident(name)) = toks.get(i + 1)
        {
            m.items.insert(name.clone());
            if vis_pub {
                m.pub_items.insert(name.clone());
            }
            if kw == "struct" || kw == "enum" {
                let c = m.containers.entry(name.clone()).or_default();
                c.is_pub |= vis_pub;
                let mut j = i + 2;
                while j < toks.len() && !matches!(toks[j], Tok::Brace(_) | Tok::Punct(';')) {
                    j += 1;
                }
                if let Some(Tok::Brace(body)) = toks.get(j) {
                    if kw == "struct" {
                        parse_struct_fields(body, c);
                    } else {
                        parse_enum_variants(body, vis_pub, c);
                    }
                    i = j + 1;
                    continue;
                }
            }
        }
        i += 1;
    }
}

fn parse_struct_fields(toks: &[Tok], c: &mut Container) {
    let mut i = 0;
    let mut expect_field = true;
    while i < toks.len() {
        if matches!(toks[i], Tok::Punct('#')) && matches!(toks.get(i + 1), Some(Tok::Bracket(_))) {
            i += 2;
            continue;
        }
        if expect_field {
            let mut vis_pub = false;
            let mut is_pub_crate = false;
            if matches!(&toks[i], Tok::Ident(v) if v == "pub") {
                if let Some(Tok::Paren(scope)) = toks.get(i + 1) {
                    if matches!(scope.as_slice(), [Tok::Ident(s)] if s == "crate" || s == "super") {
                        is_pub_crate = true;
                    } else {
                        vis_pub = true;
                    }
                    i += 2;
                } else {
                    vis_pub = true;
                    i += 1;
                }
            }
            if let Some(Tok::Ident(fname)) = toks.get(i)
                && matches!(toks.get(i + 1), Some(Tok::Punct(':')))
            {
                c.members.insert(fname.clone());
                if vis_pub && !is_pub_crate {
                    c.pub_members.insert(fname.clone());
                }
                expect_field = false;
            }
        }
        if matches!(toks.get(i), Some(Tok::Punct(','))) {
            expect_field = true;
        }
        i += 1;
    }
}

fn parse_enum_variants(toks: &[Tok], enum_is_pub: bool, c: &mut Container) {
    let mut i = 0;
    let mut expect_variant = true;
    while i < toks.len() {
        if matches!(toks[i], Tok::Punct('#')) && matches!(toks.get(i + 1), Some(Tok::Bracket(_))) {
            i += 2;
            continue;
        }
        if expect_variant && let Tok::Ident(vname) = &toks[i] {
            c.members.insert(vname.clone());
            if enum_is_pub {
                c.pub_members.insert(vname.clone());
            }
            expect_variant = false;
            i += 1;
            continue;
        }
        if matches!(toks[i], Tok::Punct(',')) {
            expect_variant = true;
        }
        i += 1;
    }
}

fn parse_impl_members(toks: &[Tok], is_trait_impl: bool, c: &mut Container) {
    let mut i = 0;
    while i < toks.len() {
        if matches!(toks[i], Tok::Punct('#')) && matches!(toks.get(i + 1), Some(Tok::Bracket(_))) {
            i += 2;
            continue;
        }
        let mut vis_pub = false;
        let mut is_pub_crate = false;
        if matches!(&toks[i], Tok::Ident(v) if v == "pub") {
            if let Some(Tok::Paren(scope)) = toks.get(i + 1) {
                if matches!(scope.as_slice(), [Tok::Ident(s)] if s == "crate" || s == "super") {
                    is_pub_crate = true;
                } else {
                    vis_pub = true;
                }
                i += 2;
            } else {
                vis_pub = true;
                i += 1;
            }
        }
        if i >= toks.len() {
            break;
        }
        if let Tok::Ident(kw) = &toks[i] {
            let fn_idx =
                if kw == "const" && matches!(toks.get(i + 1), Some(Tok::Ident(x)) if x == "fn") {
                    Some(i + 2)
                } else if matches!(kw.as_str(), "fn" | "const" | "type") {
                    Some(i + 1)
                } else {
                    None
                };
            if let Some(nidx) = fn_idx {
                if let Some(Tok::Ident(mname)) = toks.get(nidx) {
                    c.members.insert(mname.clone());
                    if (vis_pub && !is_pub_crate) || is_trait_impl {
                        c.pub_members.insert(mname.clone());
                    }
                }
                let mut j = nidx;
                while j < toks.len() && !matches!(toks[j], Tok::Brace(_) | Tok::Punct(';')) {
                    j += 1;
                }
                i = j + 1;
                continue;
            }
        }
        i += 1;
    }
}

impl CrateIndex {
    fn resolve_reexport(
        &self,
        mod_path: &str,
        name: &str,
        public_only: bool,
        visited: &mut BTreeSet<String>,
    ) -> Option<(String, String)> {
        let m = self.modules.get(mod_path)?;
        let map = if public_only {
            &m.pub_reexports
        } else {
            &m.reexports
        };
        if let Some(target) = map.get(name) {
            if !visited.insert(target.clone()) {
                return None;
            }
            if let Some((parent, item)) = target.rsplit_once("::") {
                if self.has_item(parent, item, public_only, visited) {
                    return Some((parent.to_string(), item.to_string()));
                }
            } else if self.has_item("", target, public_only, visited) {
                return Some((String::new(), target.clone()));
            }
        }
        // Check glob reexports (`*path`)
        for (k, glob_mod) in map {
            if k.starts_with('*')
                && visited.insert(format!("{glob_mod}::{name}"))
                && self.has_item(glob_mod, name, public_only, visited)
            {
                return Some((glob_mod.clone(), name.to_string()));
            }
        }
        None
    }

    fn find_container<'a>(
        &'a self,
        mod_path: &str,
        name: &str,
        public_only: bool,
        visited: &mut BTreeSet<String>,
    ) -> Option<&'a Container> {
        let m = self.modules.get(mod_path)?;
        if let Some(c) = m.containers.get(name)
            && (!public_only || c.is_pub)
        {
            return Some(c);
        }
        if let Some((tmod, tname)) = self.resolve_reexport(mod_path, name, public_only, visited) {
            return self.find_container(&tmod, &tname, public_only, visited);
        }
        None
    }

    fn has_item(
        &self,
        mod_path: &str,
        name: &str,
        public_only: bool,
        visited: &mut BTreeSet<String>,
    ) -> bool {
        let Some(m) = self.modules.get(mod_path) else {
            return false;
        };
        let set = if public_only { &m.pub_items } else { &m.items };
        if set.contains(name) {
            return true;
        }
        self.resolve_reexport(mod_path, name, public_only, visited)
            .is_some()
    }

    fn resolve_segments(&self, start_mod: &str, segs: &[&str], public_only: bool) -> bool {
        if segs.is_empty() {
            return false;
        }
        if segs.len() == 1 {
            return self.has_item(start_mod, segs[0], public_only, &mut BTreeSet::new());
        }
        let mut cur_mod = start_mod.to_string();
        for idx in 0..segs.len() - 1 {
            let s = segs[idx];
            // Module child?
            let Some(m) = self.modules.get(&cur_mod) else {
                return false;
            };
            if let Some(child_full) = m.children.get(s)
                && (!public_only || m.pub_children.contains(s))
            {
                cur_mod = child_full.clone();
                continue;
            }
            // Re-exported module or type?
            let mut visited = BTreeSet::new();
            if let Some((tmod, tname)) =
                self.resolve_reexport(&cur_mod, s, public_only, &mut visited)
            {
                let as_mod = if tmod.is_empty() {
                    tname.clone()
                } else {
                    format!("{tmod}::{tname}")
                };
                if self
                    .modules
                    .get(&as_mod)
                    .is_some_and(|cm| !public_only || cm.is_pub)
                {
                    cur_mod = as_mod;
                    continue;
                }
                if idx + 2 == segs.len()
                    && let Some(c) =
                        self.find_container(&tmod, &tname, public_only, &mut BTreeSet::new())
                {
                    let member = segs[idx + 1];
                    let ok = if public_only {
                        c.pub_members.contains(member)
                    } else {
                        c.members.contains(member)
                    };
                    if ok {
                        return true;
                    }
                }
            }
            // Container type on last-but-one segment?
            if idx + 2 == segs.len()
                && let Some(c) = self.find_container(&cur_mod, s, public_only, &mut BTreeSet::new())
            {
                let member = segs[idx + 1];
                let ok = if public_only {
                    c.pub_members.contains(member)
                } else {
                    c.members.contains(member)
                };
                if ok {
                    return true;
                }
            }
            return false;
        }
        self.has_item(
            &cur_mod,
            segs[segs.len() - 1],
            public_only,
            &mut BTreeSet::new(),
        )
    }

    fn resolve_doc_path(&self, path: &str, scope_mod: Option<&str>) -> Result<(), String> {
        let raw_segs: Vec<&str> = path.split("::").collect();
        let public_only = scope_mod.is_none();
        // These are the external paths used in the documentation. Match
        // whole names so a typo in a method or constant still fails.
        if matches!(
            path,
            "f64::EPSILON"
                | "f64::INFINITY"
                | "f64::MAX"
                | "f64::MIN_POSITIVE"
                | "f64::NAN"
                | "f64::from"
                | "f64::from_bits"
                | "isize::MAX"
                | "u32::MAX"
                | "u64::MAX"
                | "usize::MAX"
                | "std::slice::from_ref"
                | "libm::fma"
                | "plm::phtest"
                | "serde::Deserialize"
                | "serde::Serialize"
        ) {
            return Ok(());
        }
        if raw_segs.len() == 1 {
            let found = self.modules.values().any(|m| {
                ((!public_only || m.is_pub)
                    && (m.pub_items.contains(path)
                        || m.pub_reexports.contains_key(path)
                        || (!public_only && m.items.contains(path))))
                    || m.containers.iter().any(|(ty, c)| {
                        c.pub_members.contains(path)
                            && (!public_only
                                || (m.is_pub && c.is_pub)
                                || self.resolve_segments("", &[ty.as_str(), path], true))
                    })
            });
            return if found {
                Ok(())
            } else {
                Err(format!("unknown type or variant `{path}`"))
            };
        }

        // Explicit crate / marketing root paths
        if raw_segs[0] == "crate" || raw_segs[0] == "marketing" {
            let segs = &raw_segs[1..];
            if self.resolve_segments("", segs, public_only) {
                return Ok(());
            }
            // Wait: if `scope_mod` is in rustdoc, try public_only = false (crate-internal items).
            if scope_mod.is_some() && self.resolve_segments("", segs, false) {
                return Ok(());
            }
            return Err(format!("unresolved path `{path}`"));
        }

        if let Some(mpath) = scope_mod {
            if raw_segs[0] == "Self" && raw_segs.len() == 2 {
                let target = raw_segs[1];
                if let Some(m) = self.modules.get(mpath)
                    && m.containers.values().any(|c| c.members.contains(target))
                {
                    return Ok(());
                }
                return Err(format!("unresolved Self path `{path}` in module `{mpath}`"));
            }
            if raw_segs[0] == "super" {
                let mut parts: Vec<&str> = if mpath.is_empty() {
                    Vec::new()
                } else {
                    mpath.split("::").collect()
                };
                let mut idx = 0;
                while idx < raw_segs.len() && raw_segs[idx] == "super" {
                    if parts.is_empty() {
                        return Err(format!("`{path}` escapes crate root from `{mpath}`"));
                    }
                    parts.pop();
                    idx += 1;
                }
                let start = parts.join("::");
                if self.resolve_segments(&start, &raw_segs[idx..], false) {
                    return Ok(());
                }
                return Err(format!("unresolved super path `{path}` from `{mpath}`"));
            }
            // Check relative to current module (and ancestors up to crate root)
            let mut prefix_parts: Vec<&str> = if mpath.is_empty() {
                Vec::new()
            } else {
                mpath.split("::").collect()
            };
            loop {
                let p = prefix_parts.join("::");
                if self.resolve_segments(&p, &raw_segs, false) {
                    return Ok(());
                }
                if prefix_parts.is_empty() {
                    break;
                }
                prefix_parts.pop();
            }
            return Err(format!("unresolved rustdoc path `{path}` in `{mpath}`"));
        }

        // Markdown (README.md / docs/*.md): must resolve strictly against PUBLIC API
        if self.resolve_segments("", &raw_segs, true) {
            return Ok(());
        }
        // Unprefixed `Type::member` in README/docs (like `Fit::event_counts`, `RfmScore::total`, `Predictive::log_pmf`)
        if raw_segs.len() == 2 {
            let tname = raw_segs[0];
            let member = raw_segs[1];
            let mut type_exists_public = false;
            for m in self.modules.values() {
                if !m.is_pub {
                    continue;
                }
                if let Some(c) = m.containers.get(tname)
                    && c.is_pub
                {
                    type_exists_public = true;
                    if c.pub_members.contains(member) {
                        return Ok(());
                    }
                }
            }
            if type_exists_public {
                return Err(format!(
                    "public type `{tname}` exists, but has no public member `{member}` (from `{path}`)"
                ));
            }
        }
        Err(format!("unresolved markdown public path `{path}`"))
    }
}

fn is_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn extract_backtick_paths(snippet: &str) -> Vec<String> {
    let mut out = Vec::new();
    // Handle `prefix::{A, B}` braced imports cleanly
    if let Some((prefix, rest)) = snippet.split_once("::{")
        && let Some((inside, _after)) = rest.split_once('}')
    {
        let prefix = prefix.trim();
        if prefix
            .split("::")
            .all(|s| !s.is_empty() && s.bytes().all(is_ident_char))
        {
            for item in inside.split(',') {
                let item = item.trim();
                if !item.is_empty() && item.bytes().all(is_ident_char) {
                    out.push(format!("{prefix}::{item}"));
                }
            }
            return out;
        }
    }

    // Ignore DOIs (`10.1002/...`) and raw signatures/urls
    if snippet.starts_with("10.") || snippet.contains("http://") || snippet.contains("https://") {
        return out;
    }

    let bytes = snippet.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
            let start = i;
            i += 1;
            while i < bytes.len() && is_ident_char(bytes[i]) {
                i += 1;
            }
            let mut seg_count = 1usize;
            loop {
                if i + 2 <= bytes.len() && &bytes[i..i + 2] == b"::" {
                    let after_cc = i + 2;
                    if after_cc < bytes.len()
                        && (bytes[after_cc].is_ascii_alphabetic() || bytes[after_cc] == b'_')
                    {
                        i = after_cc + 1;
                        while i < bytes.len() && is_ident_char(bytes[i]) {
                            i += 1;
                        }
                        seg_count += 1;
                        continue;
                    }
                }
                break;
            }
            if seg_count >= 2 {
                // Skip if part of a DOI/AID identifier (preceded by digit/dot/slash or followed by `/` / `.`)
                let prev_ok = start == 0 || !matches!(bytes[start - 1], b'/' | b'-' | b'.');
                let next_ok = i >= bytes.len() || bytes[i] != b'/';
                if prev_ok && next_ok {
                    out.push(snippet[start..i].to_string());
                }
            }
            continue;
        }
        i += 1;
    }
    out
}

// Rust type names typically have more than one word. Leave prose,
// variables and unqualified function names to rustdoc.
fn looks_like_type(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() > 2
        && b[0].is_ascii_uppercase()
        && b[1].is_ascii_lowercase()
        && b.iter().all(u8::is_ascii_alphanumeric)
        && b[2..].iter().any(u8::is_ascii_uppercase)
        && !matches!(s, "NaN" | "RandomState" | "QuickTwoSum" | "TwoSum")
}

fn check_inline(
    index: &CrateIndex,
    label: &str,
    scope: Option<&str>,
    text: &str,
    first: usize,
) -> Vec<String> {
    let mut errs = Vec::new();
    let mut pos = 0;
    while let Some(open) = text[pos..].find('`') {
        let start = pos + open;
        let width = text[start..].bytes().take_while(|b| *b == b'`').count();
        let body = start + width;
        pos = body;
        while let Some(close) = text[pos..].find('`') {
            let end = pos + close;
            let run = text[end..].bytes().take_while(|b| *b == b'`').count();
            pos = end + run;
            if run != width {
                continue;
            }
            let line = first + text[..start].bytes().filter(|b| *b == b'\n').count();
            if scope.is_none()
                && text[..start].ends_with('[')
                && text[pos..].starts_with(']')
                && !text[pos..].starts_with("](")
                && !text[pos..].starts_with("][")
            {
                errs.push(format!("{label}:{line}: unlinked rustdoc link syntax"));
            }
            let snippet = text[body..end].trim().replace("::\n", "::");
            // Test filters name private test functions outside the library API.
            if snippet.starts_with("cargo test ") {
                break;
            }
            let mut paths = extract_backtick_paths(&snippet);
            if looks_like_type(&snippet) {
                paths.push(snippet);
            }
            for path in paths {
                if let Err(e) = index.resolve_doc_path(&path, scope) {
                    errs.push(format!("{label}:{line}: {e}"));
                }
            }
            break;
        }
    }
    errs
}

fn check_prose(
    index: &CrateIndex,
    label: &str,
    scope: Option<&str>,
    lines: &[(usize, &str)],
) -> Vec<String> {
    let mut errs = Vec::new();
    let mut fence = false;
    let mut paragraph = String::new();
    let mut first = 0;
    for &(number, line) in lines.iter().chain([(0, "")].iter()) {
        let delim = line.trim_start().starts_with("```");
        if delim {
            fence = !fence;
        }
        if delim || line.trim().is_empty() {
            errs.extend(check_inline(index, label, scope, &paragraph, first));
            paragraph.clear();
        } else if !fence {
            if paragraph.is_empty() {
                first = number;
            }
            paragraph.push_str(line.trim());
            paragraph.push('\n');
        }
    }
    errs
}

fn check_markdown_text(index: &CrateIndex, label: &str, text: &str) -> Vec<String> {
    let lines: Vec<_> = text.lines().enumerate().map(|(i, l)| (i + 1, l)).collect();
    check_prose(index, label, None, &lines)
}

fn mod_path_for_src_file(rel: &Path) -> String {
    let comps: Vec<&str> = rel
        .components()
        .filter_map(|c| c.as_os_str().to_str())
        .collect();
    if comps == ["src", "lib.rs"] {
        return String::new();
    }
    let body = &comps[1..];
    if body.len() == 1 {
        body[0].strip_suffix(".rs").unwrap().to_string()
    } else if body.last() == Some(&"mod.rs") {
        body[..body.len() - 1].join("::")
    } else {
        let mut parts: Vec<String> = body[..body.len() - 1]
            .iter()
            .map(|s| s.to_string())
            .collect();
        parts.push(
            body.last()
                .unwrap()
                .strip_suffix(".rs")
                .unwrap()
                .to_string(),
        );
        parts.join("::")
    }
}

fn check_rustdoc_text(index: &CrateIndex, label: &str, mod_path: &str, text: &str) -> Vec<String> {
    let mut errs = Vec::new();
    let mut comments = Vec::new();
    let mut skip = false;
    for (i, line) in text.lines().chain([""]).enumerate() {
        let line = line.trim_start();
        if let Some(doc) = line
            .strip_prefix("///")
            .or_else(|| line.strip_prefix("//!"))
        {
            comments.push((i + 1, doc));
        } else if line.starts_with("#[") {
            if let [Tok::Punct('#'), Tok::Bracket(attr)] = tokenize(line).as_slice() {
                skip |= test_only(attr);
            }
        } else {
            if !skip && !comments.is_empty() {
                errs.extend(check_prose(index, label, Some(mod_path), &comments));
            }
            comments.clear();
            skip = false;
        }
    }
    errs
}

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).unwrap() {
        let p = entry.unwrap().path();
        if p.is_dir() {
            collect_rs_files(&p, out);
        } else if p.extension().and_then(|s| s.to_str()) == Some("rs") {
            out.push(p);
        }
    }
}

fn build_index() -> CrateIndex {
    let mut index = CrateIndex::default();
    parse_module_file(&mut index, "", Path::new("src/lib.rs"), true);
    index
}

#[test]
fn readme_docs_and_rustdoc_paths_exist() {
    let index = build_index();
    let mut errs = Vec::new();

    let readme = fs::read_to_string("README.md").expect("README.md");
    errs.extend(check_markdown_text(&index, "README.md", &readme));

    if Path::new("docs").is_dir() {
        let mut docs: Vec<PathBuf> = fs::read_dir("docs")
            .unwrap()
            .filter_map(|e| {
                let p = e.unwrap().path();
                if p.extension().and_then(|x| x.to_str()) == Some("md") {
                    Some(p)
                } else {
                    None
                }
            })
            .collect();
        docs.sort();
        for p in docs {
            let txt = fs::read_to_string(&p).unwrap();
            errs.extend(check_markdown_text(&index, p.to_str().unwrap(), &txt));
        }
    }

    let mut rs_files = Vec::new();
    collect_rs_files(Path::new("src"), &mut rs_files);
    rs_files.sort();
    for p in rs_files {
        let mpath = mod_path_for_src_file(&p);
        if index.modules.contains_key(&mpath) {
            let txt = fs::read_to_string(&p).unwrap();
            errs.extend(check_rustdoc_text(
                &index,
                p.to_str().unwrap(),
                &mpath,
                &txt,
            ));
        }
    }

    assert!(
        errs.is_empty(),
        "Found invalid documentation code paths:\n{}",
        errs.join("\n")
    );
}

#[test]
fn validator_catches_known_broken_doc_paths() {
    let index = build_index();

    assert!(
        !check_markdown_text(&index, "README.md", "returns `Error::OutOfRange`").is_empty(),
        "must reject nonexistent Error::OutOfRange"
    );
    assert!(
        !check_markdown_text(&index, "README.md", "refuse with `ErrorKind::Precision`").is_empty(),
        "must reject nonexistent ErrorKind::Precision"
    );
    assert!(
        !check_markdown_text(
            &index,
            "README.md",
            "call `bgbb::discounted_expected_remaining`"
        )
        .is_empty(),
        "must reject removed bgbb::discounted_expected_remaining"
    );
    assert!(
        !check_markdown_text(
            &index,
            "README.md",
            "call `bgbb::Fit::discounted_expected_remaining`"
        )
        .is_empty(),
        "must reject removed bgbb::Fit::discounted_expected_remaining"
    );
    assert!(
        !check_markdown_text(
            &index,
            "README.md",
            "returns `marketing::ErrorKind::Precision`"
        )
        .is_empty(),
        "must reject nonexistent marketing::ErrorKind::Precision"
    );
    assert!(
        !check_markdown_text(
            &index,
            "docs/MODULE_GUIDE.md",
            "explicit [`ErrorKind`] refusals"
        )
        .is_empty(),
        "must reject unlinked rustdoc syntax [`ErrorKind`] in standalone markdown"
    );
    assert!(
        !check_rustdoc_text(
            &index,
            "src/logistic.rs",
            "logistic",
            "//! returning `Error::NotIdentified`"
        )
        .is_empty(),
        "must reject nonexistent Error::NotIdentified in rustdoc"
    );
}

#[test]
fn paths_in_prose_obey_scope_and_code_span_delimiters() {
    let index = build_index();
    for bad in [
        "`f64::does_not_exist`",
        "`std::not_a_real_item`",
        "``ErrorKind::NoSuchVariant``",
        "`ErrorKind::\n  NoSuchVariant`",
        "`FitForecasst`",
    ] {
        assert!(
            !check_markdown_text(&index, "guide", bad).is_empty(),
            "{bad}"
        );
    }
    assert!(
        check_markdown_text(
            &index,
            "guide",
            "`FitForecast`, `InteriorMaximum`, `std::slice::from_ref`"
        )
        .is_empty()
    );
    let check = |s| check_rustdoc_text(&index, "model", "pareto_nbd", s);
    assert!(!check("/// [`Fit::log_covariance`]").is_empty());
    assert!(check("/// [`Fit::predict`]").is_empty());
    assert!(check("/// Run `cargo test --lib private::test`.").is_empty());
    assert!(
        check(
            "#[cfg(all(test, repository_tests))]\n/// [`ErrorKind::NoSuchVariant`]\nfn probe() {}"
        )
        .is_empty()
    );
    assert!(check("/// [`ErrorKind::NoSuchVariant`]\n#[cfg(test)]\nfn probe() {}").is_empty());
    assert_eq!(
        check("#[cfg(test)]\nfn probe() {}\n/// `Fit::log_covariance`").len(),
        1
    );
}

#[test]
fn bounds_do_not_replace_the_implementing_type() {
    for (header, is_trait) in [
        ("<T> Example<T> where T: Clone", false),
        ("<T> Display for names::Example<T> where T: Debug", true),
    ] {
        assert_eq!(
            impl_target(&tokenize(header)),
            (Some("Example".into()), is_trait)
        );
    }
}

#[test]
fn the_timed_design_counts_its_constant_separately() {
    // Twelve columns, the first fixed at one. Panel fits receive the other eleven.
    let timing = include_str!("../CHANGELOG.md")
        .split("\n\n")
        .find(|paragraph| paragraph.contains("200,000 rows") && paragraph.contains("fit_firth"))
        .unwrap();
    let design_width = 12;
    assert!(timing.contains(&format!("{} predictors", design_width - 1)));
    assert!(timing.contains("intercept"));
}

#[test]
fn the_shelf_ranking_in_the_function_agrees_with_the_model() {
    // The attraction weight belongs in the gain even with a single slot.
    let source = include_str!("../src/assortment.rs");
    let formula = "v_i (w_i - lambda)";
    let (model, functions) = source
        .split_once("pub const MAX_ASSORTMENT_PRODUCTS")
        .unwrap();
    let instructions = functions
        .split_once("pub fn optimize_mnl_assortment")
        .unwrap()
        .0;
    assert!(model.contains(formula));
    assert!(
        instructions
            .lines()
            .any(|line| line.starts_with("///") && line.contains(formula))
    );
}
