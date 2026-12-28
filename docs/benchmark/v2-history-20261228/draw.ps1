# Recreate the dated benchmark figure on Windows from the verified snapshot.
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing
$chart = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'history.json') -Raw -Encoding UTF8 | ConvertFrom-Json
foreach($zoom in @(2,0.5)){
$canvas = [System.Drawing.Bitmap]::new([int](2400*$zoom),[int](4120*$zoom))
$g = [System.Drawing.Graphics]::FromImage($canvas)
$g.ScaleTransform($zoom,$zoom)
$g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
$g.TextRenderingHint = [System.Drawing.Text.TextRenderingHint]::AntiAliasGridFit
$ink='#12253F'
$sub='#526780'
$muted='#64778B'
$blue='#125AC5'
$grid='#DDE5EB'
$white='#FFFFFF'
$paper='#F3F6F9'
$series=@('#7142B1','#B93F69','#AF5A00','#007E72','#125AC5')
$fonts=@{}
function Get-ChartColor([string]$hex) { [System.Drawing.ColorTranslator]::FromHtml($hex) }
function Write-ChartLabel([string]$s,[double]$x,[double]$y,[int]$size,[string]$col=$ink,[bool]$bold=$false,[string]$align='left') {
    $key="$size-$bold"
    if (!$fonts.ContainsKey($key)) {
        $style=if($bold){[System.Drawing.FontStyle]::Bold}else{[System.Drawing.FontStyle]::Regular}
        $fonts[$key]=[System.Drawing.Font]::new('Microsoft YaHei UI',$size,$style,[System.Drawing.GraphicsUnit]::Pixel)
    }
    $font=$fonts[$key]
    $brush=[System.Drawing.SolidBrush]::new((Get-ChartColor $col))
    $fmt=[System.Drawing.StringFormat]::GenericTypographic.Clone()
    $fmt.LineAlignment=[System.Drawing.StringAlignment]::Center
    if($align -eq 'right'){$fmt.Alignment=[System.Drawing.StringAlignment]::Far}
    if($align -eq 'center'){$fmt.Alignment=[System.Drawing.StringAlignment]::Center}
    $g.DrawString($s,$font,$brush,[System.Drawing.PointF]::new($x,$y),$fmt)
    $fmt.Dispose()
    $brush.Dispose()
}
function Add-ChartBox([double]$x,[double]$y,[double]$w,[double]$h,[string]$col){
    $b=[System.Drawing.SolidBrush]::new((Get-ChartColor $col))
    $g.FillRectangle($b,[single]$x,[single]$y,[single]$w,[single]$h)
    $b.Dispose()
}
function Add-ChartLine([double]$x,[double]$y,[double]$u,[double]$v,[string]$c,[double]$width=2,[bool]$dash=$false){
    $pen=[System.Drawing.Pen]::new((Get-ChartColor $c),[single]$width)
    if($dash){$pen.DashStyle=[System.Drawing.Drawing2D.DashStyle]::Dash}
    $g.DrawLine($pen,[single]$x,[single]$y,[single]$u,[single]$v)
    $pen.Dispose()
}
function Add-ChartPoint([double]$x,[double]$y,[double]$r,[string]$c){
    $b=[System.Drawing.SolidBrush]::new((Get-ChartColor $c))
    $g.FillEllipse($b,[single]($x-$r),[single]($y-$r),[single](2*$r),[single](2*$r))
    $b.Dispose()
}
function Format-ChartPercent([double]$v) { if($v -ge 0){return ('+{0:F2}%' -f $v)};return ('−{0:F2}%' -f (-$v)) }
function Add-ChartSeries([bool]$long,[int]$left,[int]$right,[int]$textRight){
    $rows=@($chart.rows|Where-Object {$_.long -eq $long})
    $first=$rows[0]
    $last=$rows[-1]
    $caption=if($long){'独立长答'}else{'长短混合请求'}
    $interval=($right-$left)/($rows.Count-1)
    $top=320
    $bottom=762
    $scale=($bottom-$top)/160
    $dayBreak=@($rows|Where-Object {$_.date -eq '2026-12-27'}).Count
    $boundary=$left+($dayBreak-0.5)*$interval
    Write-ChartLabel $caption ($left-50) 224 34 $ink $true
    $dateText='12.27 '+$first.stamp.Substring(0,5)+'  –  12.28 '+$last.stamp.Substring(0,5)+'    /    '+$rows.Count+' 轮'
    Write-ChartLabel $dateText ($left-50) 269 23 $sub
    Add-ChartBox $boundary $top ($right-$boundary) ($bottom-$top) '#F4F8FD'
    Add-ChartLine $boundary $top $boundary $bottom '#A9BDD6' 2 $true
    Write-ChartLabel '28 日' ($boundary+11) ($top+23) 19 $sub
    for($value=0;$value -le 160;$value+=40){
        $py=$bottom-$scale*$value
        Add-ChartLine $left $py $right $py $grid 2
        Write-ChartLabel "$value" ($left-12) $py 22 $muted $false 'right'
    }
    $gap=[Math]::Max(1,[Math]::Ceiling(85.0/$interval))
    for($i=0;$i -lt $rows.Count;$i++){
        $x=$left+$i*$interval
        if(($i%$gap -eq 0 -and $rows.Count-1-$i -ge $gap-1) -or $i -eq $rows.Count-1){
            Write-ChartLabel $rows[$i].id $x 790 21 $ink $true 'center'
            Write-ChartLabel $rows[$i].stamp.Substring(0,5) $x 822 19 $sub $false 'center'
        }
    }
    $previous=800
    for($j=0;$j -lt 5;$j++){
        $col=$series[$j]
        $prevY=0
        for($i=0;$i -lt $rows.Count;$i++){
            $x=$left+$i*$interval
            $y=$bottom-$scale*$rows[$i].speed[$j]
            if($i){Add-ChartLine ($x-$interval) $prevY $x $y $col 5 ($rows[$i].id -eq '0480')}
            $prevY=$y
        }
        for($i=0;$i -lt $rows.Count;$i++){
            $x=$left+$i*$interval
            $y=$bottom-$scale*$rows[$i].speed[$j]
            $r=if($i -eq $rows.Count-1){9}else{6}
            Add-ChartPoint $x $y ($r+1.5) $white
            Add-ChartPoint $x $y $r $col
        }
        $t=[math]::Min($y,$previous-38)
        $previous=$t
        Add-ChartLine ($right+10) $y ($right+28) $t $col 2
        $speed='{0:F2}' -f $last.speed[$j]
        Write-ChartLabel ($chart.ws[$j].ToString()+' 路') ($right+35) $t 20 $col $true
        Write-ChartLabel $speed $textRight $t 25 $col $true 'right'
    }
}
try {
$g.Clear((Get-ChartColor $paper))
Add-ChartBox 0 0 2400 245 $ink
Write-ChartLabel 'AIOS    /    GPU-FIRST  V2      +      QWEN4-35B-A3B' 78 54 28 '#86DCD1' $true
Write-ChartLabel '从首次生成到五档并发' 72 132 66 $white $true
Write-ChartLabel '自研 DX12 / HLSL     ·     Ryzen 9 8945HX     ·     32 GB RAM     ·     RTX 5070 Laptop 8 GB' 79 204 27 '#D4E2F3'
Write-ChartLabel '2026.12.24   —   12.28' 2320 88 41 $white $true right
Write-ChartLabel '0131 架构立项    /    0480 混合复测' 2320 150 28 '#D4E2F3' $false right
Write-ChartLabel '解码吞吐   token/s     ·     多路取总量' 2320 200 25 '#D4E2F3' $false right
Add-ChartBox 48 277 2304 724 $white
Write-ChartLabel '01    单路速度演进' 95 340 40 $ink $true
$colors=@('#9C5917','#8D58AF','#007E72',$blue)
$names=@('全 Q8','早期全 Q4','Q4 长短混合','Q4 独立长答')
for($k=0;$k -lt 4;$k++){
 $x=1050+$k*318
 Add-ChartLine $x 342 ($x+55) 342 $colors[$k] 7
 Write-ChartLabel $names[$k] ($x+75) 340 27 $colors[$k] $true
}
for($v=0;$v -le 80;$v+=20){
 $y=858-5.1*$v
 Add-ChartLine 156 $y 2256 $y $grid
 Write-ChartLabel "$v" 134 $y 24 $muted $false right
}
$prev=@{}
for($i=0;$i -lt $chart.main.Count;$i++){
 $r=$chart.main[$i];$x=156+84*$i;$y=858-5.1*$r.speed[0]
 $k=@('全 Q8','早期全 Q4','长短混合','独立长答').IndexOf($r.group)
 $c=$colors[$k]
 if($prev.ContainsKey($k)){Add-ChartLine $prev[$k][0] $prev[$k][1] $x $y $c 7 ($r.id -eq '0480')}
 $prev[$k]=@($x,$y)
 Add-ChartPoint $x $y 12 $white
 Add-ChartPoint $x $y 8 $c
 Write-ChartLabel $r.id $x 892 22 $sub $true center
 if($i -in @(0,5,8,12,13,15,18,20,24,25)){
  $dy=if($i -in @(20,25)){44}else{-42}
  Write-ChartLabel ('{0:F2}' -f $r.speed[0]) $x ($y+$dy) 29 $c $true center
 }
}
Write-ChartLabel '0144   显存状态常驻与 FP16 KV' 155 490 28 $ink $true
Write-ChartLabel '0167   复用与并行投影' 155 543 28 $ink $true
Write-ChartLabel '0206   按显存预算扩展常驻专家' 155 596 28 $ink $true
Write-ChartLabel '横轴按选取的实验等距排列。精度、题组和输出长度有变化，跨阶段只读速度水平。虚线连接加入 20% 新题的 0480。' 100 955 26 $sub
Add-ChartBox 48 1029 2304 590 $white
Write-ChartLabel '早期五档吞吐' 95 1080 34 $ink $true
Write-ChartLabel '0150   首轮合批      /      0155   分阶段调度      /      0160   同批缓存保护      /      0206   预算内扩展常驻' 2300 1082 25 $sub $false right
for($k=0;$k -lt 3;$k++){
 $a=$chart.early[$k]
 $left=148+760*$k
 $right=$left+448
 $title=@('全 Q8','Q8 + Q4','全 Q4')[$k]
 Write-ChartLabel $title ($left-45) 1150 29 $ink $true
 for($v=0;$v -le 36;$v+=9){
  $y=1540-9.2*$v
  Add-ChartLine $left $y $right $y $grid
  Write-ChartLabel "$v" ($left-15) $y 21 $sub $false right
 }
 $lastY=1590
 foreach($j in (0..4 | Sort-Object { $a[-1].speed[$_] })){
  $c=$series[$j]
  for($i=0;$i -lt $a.Count;$i++){
   $x=$right-($a.Count-1-$i)*149
   $y=1540-9.2*$a[$i].speed[$j]
   if($i){Add-ChartLine ($x-149) $yp $x $y $c 5}
   if(!$j){Write-ChartLabel $a[$i].id $x 1578 22 $sub $true center}
   Add-ChartPoint $x $y 7 $c
   $yp=$y
  }
  $t=[Math]::Min([double]$y,([double]$lastY-36))
  $lastY=$t
  Add-ChartLine ($x+8) $y ($x+30) $t $c 2
  Write-ChartLabel ($chart.ws[$j].ToString()+' 路') ($x+36) $t 20 $c $true
  Write-ChartLabel ('{0:F2}' -f $a[-1].speed[$j]) ($x+163) $t 23 $c $true right
 }
}
$g.TranslateTransform(0,1472)
Add-ChartBox 48 177 2304 688 $white
Add-ChartLine 1195 216 1195 826 $grid 2
Add-ChartSeries $false 147 953 1157
Add-ChartSeries $true 1292 2098 2310
$g.ResetTransform()
$g.ScaleTransform($zoom,$zoom)
$g.TranslateTransform(0,620)
Add-ChartBox 48 1748 2304 415 $white
Write-ChartLabel '02    历史基准与最新配置' 95 1808 38 $ink $true
Write-ChartLabel '0448 配置 4    /    全 Q4 权重   ·   INT16 激活   ·   FP16 KV' 2300 1809 26 $sub $false right
function Write-Widths([int]$y){
 for($j=0;$j -lt 5;$j++){Write-ChartLabel ($chart.ws[$j].ToString()+' 路') (1090+270*$j) $y 26 $series[$j] $true center}
}
Write-Widths 1876
Write-ChartLabel '实验与题组' 105 1876 25 $sub
$labels=@('0374    历史记录  /  原 16 题','0480    复测  /  同 16 题同批次','0480    混排  /  原 16 题 + 新 4 题','0448    独立长答')
for($i=0;$i -lt 4;$i++){
 $y=1932+$i*54
 if($i -eq 2){Add-ChartBox 82 ($y-26) 2236 52 '#E3F5F1'}
 Write-ChartLabel $labels[$i] 106 $y 28 $ink ($i -gt 0)
 for($j=0;$j -lt 5;$j++){Write-ChartLabel ('{0:F2}' -f $chart.comp[$i][$j]) (1090+270*$j) $y 30 $ink ($i -gt 0) center}
}
Write-ChartLabel '0374 仅引用存档。0480 重放的 160 份输出与路由均一致。混排 8、16 路计入最后 4 题的独立尾批。' 106 2137 23 $sub
Add-ChartBox 48 2195 2304 1212 $white
Write-ChartLabel '03    20 组技术对照' 95 2253 40 $ink $true
Write-ChartLabel '每行只对比同一轮的两套方案。绿色为提速，红色为降速，空档未列入该组比较。' 2302 2255 26 $sub $false right
Write-Widths 2320
Write-ChartLabel '轮次' 106 2320 25 $sub
Write-ChartLabel '技术或配置组合' 266 2320 25 $sub
for($i=0;$i -lt $chart.gains.Count;$i++){
 $r=$chart.gains[$i];$y=2376+49*$i
 if($i%2 -eq 0){Add-ChartBox 85 ($y-24) 2230 48 '#F5F8FB'}
 Write-ChartLabel $r.id 106 $y 24 $sub $true
 Write-ChartLabel $r.title 266 $y 26 $ink $true
 for($j=0;$j -lt 5;$j++){
  $x=1090+270*$j;$v=$r.gains[$j]
  if($null -eq $v){Write-ChartLabel '—' $x $y 26 $muted $false center;continue}
  $c=if($v -lt 0){'#AF3854'}elseif($v -ge 20){$white}else{'#00685B'}
  $bg=if($v -lt 0){'#FCECEF'}elseif($v -ge 20){'#00776C'}elseif($v -ge 5){'#C4EBE2'}else{'#EDFAF6'}
  Add-ChartBox ($x-132) ($y-22) 264 44 $bg
  Write-ChartLabel (Format-ChartPercent $v) $x $y 26 $c $true center
 }
}
Write-ChartLabel '组合存在重叠，百分比不可累加。0415 与 0416 均以各自的对照配置为基准。详细配置、题组与原始记录见随图数据表。' 105 3369 24 $sub
Write-ChartLabel 'AIOS    /    INFERENCE LAB       •       35B   PERFORMANCE HISTORY' 78 3450 24 $sub $true
Write-ChartLabel '47 组记录     /     截至 2026.12.28  23:57  北京时间' 2316 3450 24 $sub $true right
$name=if($zoom -eq 2){'history.png'}else{'preview.png'}
$canvas.Save((Join-Path $PSScriptRoot $name),[System.Drawing.Imaging.ImageFormat]::Png)
} finally {
 foreach($font in $fonts.Values){$font.Dispose()}
 $g.Dispose()
 $canvas.Dispose()
}
}
