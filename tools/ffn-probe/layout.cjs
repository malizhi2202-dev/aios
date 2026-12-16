const fs=require('node:fs');
fs.copyFileSync(__dirname+'/replay.rs','replay.rs');
let core=fs.readFileSync('engine/src/core.rs','utf8').replaceAll('\r\n','\n');
let layout=core.slice(core.indexOf('const BASE: usize'),core.indexOf('pub(crate) fn head_activation'));
if(!layout.includes('fn layers()')) throw Error('layout changed');
fs.writeFileSync('layout.inc',layout);
