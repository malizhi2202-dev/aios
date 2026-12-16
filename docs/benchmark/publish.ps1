#requires -Version 7
$ErrorActionPreference='Stop'
$root=(Resolve-Path "$PSScriptRoot/../..").Path
$dest=Join-Path $root 'output'
if(!(Test-Path $dest)){New-Item -ItemType Directory $dest |Out-Null}
$guides=[ordered]@{
    'aios-inference/README.md'='engine'
    'aios-terminal/README.md'='classic'
    'docs/AIOS-Desktop-C-quickstart.md'='desktop'
    'docs/APP-DEVELOPMENT.md'='apps-zh'
    'docs/APP-DEVELOPMENT.en.md'='apps-en'
    'desktop-c/tests/dialog_suite/README.md'='tests'
    'AIOS-TESTING.md'='testing'
    'ROADMAP.md'='roadmap'
}
function Convert-AiosReport([string]$name,[string]$language) {
    $html=(ConvertFrom-Markdown -Path "$root/$name").Html
    # Resolve relative links from each guide before embedding it in this single file.
    $base=[uri]::new([IO.Path]::GetFullPath("$root/$name"))
    $repo=[uri]::new("$root/")
    $html=[regex]::Replace($html,'href="(?![a-zA-Z]+:|#)([^"]+)"',{
        param($link)
        $resolved=[uri]::new($base,$link.Groups[1].Value)
        $target=$repo.MakeRelativeUri($resolved).ToString()
        if($guides.Contains($target)){$target='#'+$guides[$target]}
        'href="'+$target+'"'
    })
    if($name -in 'README.md','README.en.md'){
        # Keep the two-column layout specific to the web export.
        $card='(<p><strong>[^\r\n]*?</p>\s*<p><img src="docs/benchmark/[^"]+" [^>]+></p>)'
        $html=[regex]::Replace($html,($card+'\s*'+$card),'<div class="gallery"><div>$1</div><div>$2</div></div>')
    }
    $html=$html.Replace('href="BENCHMARK.en.md"','href="#report-en"').Replace('href="BENCHMARK.md"','href="#report-zh"')
    $html=$html.Replace('href="README.en.md"','href="#en"').Replace('href="README.md"','href="#zh"')
    $html=$html.Replace('href="docs/benchmark/viewer.html"','href="#viewer"')
    $html=$html.Replace('href="docs/benchmark/compare.html"','href="#compare"')
    $html=[regex]::Replace($html,'(src|href)="(docs/benchmark/[^"]+\.(?:png|svg|gif))"',{
        param($m)
        $mime=if($m.Groups[2].Value.EndsWith('.svg')){'svg+xml'}elseif($m.Groups[2].Value.EndsWith('.gif')){'gif'}else{'png'}
        $data=[Convert]::ToBase64String([IO.File]::ReadAllBytes((Join-Path $root $m.Groups[2].Value)))
        $m.Groups[1].Value+'="data:image/'+$mime+';base64,'+$data+'"'
    })
    $html=$html -replace 'href="(?!https:|#|data:)','href="../'
    $html=$html -replace ' id="([^"]+)"',(' id="'+$language+'-$1"')
    return $html.Replace('<table>','<div class="scroll"><table>').Replace('</table>','</table></div>')
}
$zh=Convert-AiosReport README.md zh
$reportZh=Convert-AiosReport BENCHMARK.md report-zh
$en=Convert-AiosReport README.en.md en
$reportEn=Convert-AiosReport BENCHMARK.en.md report-en
$guideHtml=($guides.GetEnumerator() | ForEach-Object {
    $body=Convert-AiosReport $_.Key $_.Value
    "<article id='$($_.Value)' hidden>$body</article>"
}) -join "`n"
$viewer=[Net.WebUtility]::HtmlEncode([IO.File]::ReadAllText("$PSScriptRoot/viewer.html"))
$compare=[Net.WebUtility]::HtmlEncode([IO.File]::ReadAllText("$PSScriptRoot/compare.html"))
$header=@'
<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>AIOS and Windows · Inference report 2026.12</title>
<style>
*{box-sizing:border-box}html{scroll-padding-top:82px}body{margin:0;color:#172f42;background:#f7f9fb;font:17px/1.78 "Segoe UI","Microsoft YaHei",sans-serif}
nav{background:#0d1b2b;color:#67e4c8;padding:16px 6%;display:flex;align-items:center;gap:22px;position:sticky;top:0;z-index:2;font-size:15px}nav b{margin-right:auto;letter-spacing:2px}nav a{color:#fff;text-decoration:none}main{max-width:1110px;margin:auto;padding:12px 34px 80px}h1{font-size:clamp(30px,4.5vw,54px);line-height:1.24;letter-spacing:-1px;margin:39px 0 12px}h2{margin:54px 0 19px;border-top:1px solid #c7d4dd;padding-top:22px;font-size:29px;line-height:1.32}h3{font-size:22px}p,li{max-width:98ch}li{margin:8px 0}strong{color:#006857}a{color:#055d91;text-underline-offset:4px}.gallery{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}.gallery>div{display:flex;flex-direction:column}.gallery p:last-child{margin-top:auto}img{width:100%;height:auto;display:block;cursor:zoom-in;border-radius:10px}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;background:white}th,td{text-align:left;padding:12px 16px;border-bottom:1px solid #d9e1e9}th{color:#e5f3ff;background:#152e45}tr:has(img) td:first-child{width:14%}td:has(img){width:43%;padding:5px}td img{border-radius:4px;min-width:220px}tr:hover td{background:#edf7f9}code{font: .9em/1.65 Consolas,monospace;overflow-wrap:anywhere;background:#e5ebf1;padding:2px 4px;border-radius:4px}pre{padding:16px;background:#0d1b2b;color:#e1f4ff;overflow:auto;border-radius:8px}pre code{background:transparent}.scroll{overflow:auto;border-radius:10px}iframe{width:100%;height:760px;border:0;border-radius:14px}dialog{max-width:96vw;border:none;background:none;padding:0}dialog::backdrop{background:#000b}dialog img{max-height:93vh;object-fit:contain;cursor:zoom-out}#viewer{margin-top:12px} @media(max-width:690px){nav{font-size:12px;gap:10px;flex-wrap:wrap}nav b{display:none}.gallery{grid-template-columns:1fr}iframe{height:1020px}nav b{font-size:0}nav b:after{content:'AIOS';font-size:14px}main{padding:10px 15px}body{font-size:16px}th,td{font-size:14px;white-space:nowrap;padding:8px}}
</style><nav><b>AIOS + Windows &nbsp; / &nbsp; 2026.12.16</b><a href="#zh">中文</a><a href="#en">English</a><a id="report-link" href="#report-zh">报告 / Report</a><a href="#compare">实测对比 / Compare</a><a href="#viewer">逐轮记录 / Trials</a></nav>
'@
$tail=@'
<dialog><img alt="Full size"></dialog><script>
const $=q=>document.querySelector(q)
function language(){
 const routes=Array.from(document.querySelectorAll('main > [id]'),node=>node.id)
 const page=routes.includes(location.hash.slice(1))?location.hash.slice(1):'zh'
 for(const id of routes)document.getElementById(id).hidden=id!==page
 const lang=page.endsWith('en')?'en':'zh'
 document.documentElement.lang=lang
 $('#report-link').href='#report-'+lang
 window.scrollTo(0,0)
}
window.onhashchange=language;language()
document.querySelectorAll('article img,article a[href^="data:image/"]').forEach(im=>im.onclick=e=>{
 e.preventDefault()
 e.stopPropagation()
 $('dialog img').src=im.src||im.href
 $('dialog').showModal()
})
$('dialog').onclick=()=>$('dialog').close()
</script></html>
'@
$page=$header+"<main><article id='zh'>$zh</article><article id='en' hidden>$en</article><article id='report-zh' hidden>$reportZh</article><article id='report-en' hidden>$reportEn</article>$guideHtml<section id='compare' hidden><iframe title='Measured comparison' srcdoc=`"$compare`"></iframe></section><section id='viewer' hidden><iframe title='Trials' srcdoc=`"$viewer`"></iframe></section></main>"+$tail
[IO.File]::WriteAllText("$dest/AIOS-Inference.html",$page,[Text.UTF8Encoding]::new($false))
