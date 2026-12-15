use aios::package_builder::{
    build_signed_package, CapabilityManifest, PackageManifest,
};
use sha2::{Digest, Sha256};
use std::error::Error;
use std::fs;
use std::path::Path;

struct RawCapability {
    id: String,
    input_schema: String,
    input_schema_version: u16,
    output_schema: String,
    output_schema_version: u16,
    permissions: Vec<String>,
    side_effect_flags: u16,
}

struct SourceManifest {
    app_id: String,
    version: [u16; 3],
    abi_min: u16,
    abi_max: u16,
    capabilities: Vec<RawCapability>,
}

fn main() {
    if let Err(error) = run() {
        eprintln!("package-builder: {error}");
        std::process::exit(2);
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 6 {
        return Err("usage: package-builder <manifest.txt> <elf> <private-key.hex> <key-id.hex> <output.aiospkg>".into());
    }
    let manifest_text = fs::read_to_string(&args[1])?;
    let source = parse_manifest(&manifest_text)?;
    let elf = fs::read(&args[2])?;
    let private_key = read_hex::<32>(&args[3])?;
    let key_id = read_hex::<16>(&args[4])?;
    let permission_lists: Vec<Vec<&str>> = source
        .capabilities
        .iter()
        .map(|capability| capability.permissions.iter().map(String::as_str).collect())
        .collect();
    let capabilities: Vec<CapabilityManifest<'_>> = source
        .capabilities
        .iter()
        .zip(permission_lists.iter())
        .map(|(capability, permissions)| CapabilityManifest {
            id: &capability.id,
            input_schema: &capability.input_schema,
            input_schema_version: capability.input_schema_version,
            output_schema: &capability.output_schema,
            output_schema_version: capability.output_schema_version,
            requested_permissions: permissions,
            side_effect_flags: capability.side_effect_flags,
        })
        .collect();
    let manifest = PackageManifest {
        app_id: &source.app_id,
        app_version: source.version,
        abi_min: source.abi_min,
        abi_max: source.abi_max,
        manifest_schema_version: 1,
        capabilities: &capabilities,
    };
    let package = build_signed_package(&manifest, &elf, key_id, &private_key)
        .map_err(|error| format!("package signing failed: {error:?}"))?;
    let output = Path::new(&args[5]);
    fs::write(output, &package)?;
    let digest = Sha256::digest(&package);
    println!("AIOSPKG BUILT app={} bytes={} sha256={digest:x}", source.app_id, package.len());
    Ok(())
}

fn parse_manifest(text: &str) -> Result<SourceManifest, Box<dyn Error>> {
    let mut app_id = None;
    let mut version = None;
    let mut abi_min = None;
    let mut abi_max = None;
    let mut capabilities = Vec::new();
    for (line_number, raw_line) in text.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (key, value) = line.split_once('=').ok_or_else(|| format!("manifest line {} has no '='", line_number + 1))?;
        match key.trim() {
            "app_id" if app_id.is_none() => app_id = Some(value.trim().to_owned()),
            "version" if version.is_none() => version = Some(parse_version(value.trim())?),
            "abi_min" if abi_min.is_none() => abi_min = Some(value.trim().parse::<u16>()?),
            "abi_max" if abi_max.is_none() => abi_max = Some(value.trim().parse::<u16>()?),
            "capability" => capabilities.push(parse_capability(value.trim())?),
            "app_id" | "version" | "abi_min" | "abi_max" => {
                return Err(format!("duplicate manifest field '{}'", key.trim()).into());
            }
            other => return Err(format!("unknown manifest field '{other}'").into()),
        }
    }
    Ok(SourceManifest {
        app_id: app_id.ok_or("missing app_id")?,
        version: version.ok_or("missing version")?,
        abi_min: abi_min.ok_or("missing abi_min")?,
        abi_max: abi_max.ok_or("missing abi_max")?,
        capabilities,
    })
}

fn parse_version(value: &str) -> Result<[u16; 3], Box<dyn Error>> {
    let parts: Vec<u16> = value.split('.').map(str::parse).collect::<Result<_, _>>()?;
    parts.try_into().map_err(|_| "version must have three numeric components".into())
}

fn parse_capability(value: &str) -> Result<RawCapability, Box<dyn Error>> {
    let parts: Vec<&str> = value.split('|').collect();
    if parts.len() != 7 {
        return Err("capability requires id|input-schema|input-version|output-schema|output-version|permissions|side-effects".into());
    }
    let permissions = if parts[5].is_empty() {
        Vec::new()
    } else {
        parts[5].split(',').map(str::to_owned).collect()
    };
    Ok(RawCapability {
        id: parts[0].to_owned(),
        input_schema: parts[1].to_owned(),
        input_schema_version: parts[2].parse()?,
        output_schema: parts[3].to_owned(),
        output_schema_version: parts[4].parse()?,
        permissions,
        side_effect_flags: parts[6].parse()?,
    })
}

fn read_hex<const N: usize>(path: &str) -> Result<[u8; N], Box<dyn Error>> {
    let text = fs::read_to_string(path)?;
    let bytes = text.trim().as_bytes();
    if bytes.len() != N * 2 {
        return Err(format!("{} must contain exactly {} hexadecimal digits", path, N * 2).into());
    }
    let mut output = [0u8; N];
    for (index, pair) in bytes.chunks_exact(2).enumerate() {
        output[index] = (hex_digit(pair[0])? << 4) | hex_digit(pair[1])?;
    }
    Ok(output)
}

fn hex_digit(value: u8) -> Result<u8, Box<dyn Error>> {
    match value {
        b'0'..=b'9' => Ok(value - b'0'),
        b'a'..=b'f' => Ok(value - b'a' + 10),
        b'A'..=b'F' => Ok(value - b'A' + 10),
        _ => Err("invalid hexadecimal key byte".into()),
    }
}
