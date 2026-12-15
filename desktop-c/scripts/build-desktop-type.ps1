# Rasterize a small OFL Noto Sans SC and Cascadia Mono subset. No font engine in the guest.
$ErrorActionPreference='Stop'
Add-Type -AssemblyName System.Drawing
Add-Type -ReferencedAssemblies System.Drawing.Common,System.Drawing.Primitives,System.Private.Windows.Core,System.Private.Windows.GdiPlus,System.Drawing -TypeDefinition @"
using System;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Text;
using System.IO;
public class DesktopType {
    static void Icon(Graphics g, char c) {
        var ink = Brushes.White;
        using var pen = new Pen(Color.White,1.7f);
        pen.StartCap=pen.EndCap=LineCap.Round;
        pen.LineJoin=LineJoin.Round;
        void Line(params int[] points) {
            var path = new Point[points.Length/2];
            for(int i=0;i<path.Length;i++)path[i]=new Point(points[i*2],points[i*2+1]);
            g.DrawLines(pen,path);
        }
        void Round(int x,int y,int w,int h,int d) {
            using var p=new GraphicsPath();
            p.AddArc(x,y,d,d,180,90); p.AddArc(x+w-d,y,d,d,270,90);
            p.AddArc(x+w-d,y+h-d,d,d,0,90); p.AddArc(x,y+h-d,d,d,90,90);
            p.CloseFigure();g.DrawPath(pen,p);
        }
        switch(c) {
        case '◈': case '✦':
            for(int i=0;i<4;i++){
                using var p=new GraphicsPath();
                p.AddBezier(11,1,11,10,6,11,1,11);
                p.AddBezier(1,11,5,5,5,5,11,1);
                g.FillPath(ink,p);
                g.TranslateTransform(12,12);g.RotateTransform(90);g.TranslateTransform(-12,-12);
            }break;
        case '＋':Line(5,12,19,12); Line(12,5,12,19); break;
        case '▢':Round(3,4,18,15,7); Line(6,19,5,22,11,19);Line(8,10,16,10); Line(8,14,12,14);break;
        case '▤':Line(3,6,3,18,5,20,19,20,21,18,21,9,19,7,12,7,10,4,5,4,3,6);Line(4,10,20,10);break;
        case '▣':Round(2,4,20,16,5);Line(6,9,9,12,6,15);Line(12,15,16,15);break;
        case '▦':foreach(int i in new[]{4,14})foreach(int j in new[]{4,14})Round(i,j,6,6,3);break;
        case '⚙':foreach(int i in new[]{6,12,18}){int x=i==12?8:16;Line(3,i,x-3,i);Line(x+3,i,21,i);g.DrawEllipse(pen,x-2.5f,i-2.5f,5,5);} break;
        case '◉': Round(9,2,6,13,6);g.DrawArc(pen,5,5,14,14,0,180);Line(12,19,12,22);break;
        case '↑': Line(12,20,12,4);Line(5,11,12,4,19,11);break;
        case '↗': Line(6,18,18,6,8,6);Line(18,6,18,16);break;
        case '✓':g.DrawEllipse(pen,3,3,18,18); Line(8,12,11,15,17,9);break;
        case '◷':g.DrawEllipse(pen,3,3,18,18);Line(12,7,12,12,16,14);break;
        case '▧':Round(4,4,16,17,4);Round(9,2,6,4,3);Line(8,12,11,15,16,10);break;
        case '▷':Line(7,4,20,12,7,20,7,4);break;
        case '⌨':Round(2,5,20,14,4);Line(9,16,15,16);for(int i=6;i<=18;i+=4)for(int j=9;j<=12;j+=3)g.FillEllipse(ink,i-1,j-1,2,2);break;
        case '◆':g.FillPolygon(ink,new Point[]{new Point(2,2),new Point(5,20),new Point(10,15),new Point(14,22),new Point(17,20),new Point(13,13),new Point(20,12)});break;
        case '◌':Line(2,2,5,20,10,15,14,22,17,20,13,13,20,12,2,2);break;
        case '●':g.FillEllipse(ink,3,3,18,18);break;
        case '□':Round(5,5,14,14,3);break;
        case '─':Line(5,12,19,12);break;
        case '×':Line(6,6,18,18);Line(18,6,6,18);break;
        }
    }
    public static void Generate(string path,string chars) {
        using var output = new BinaryWriter(File.Create(path));
        using var advances=new BinaryWriter(File.Create(Path.ChangeExtension(path,"widths")));
        using var bmp=new Bitmap(80,80);
        using var g=Graphics.FromImage(bmp);
        g.TextRenderingHint=TextRenderingHint.AntiAliasGridFit;
        g.SmoothingMode=SmoothingMode.AntiAlias;
        var fmt=StringFormat.GenericTypographic;
        fmt.FormatFlags |= StringFormatFlags.MeasureTrailingSpaces;
        for(int face=0;face<7;face++){
            int size=new[]{14,16,20,26,16,20,56}[face];
            string family=face==4?"Cascadia Mono":face>=2?"Noto Sans SC Medium":"Noto Sans SC";
            using var font=new Font(family,size,FontStyle.Regular,GraphicsUnit.Pixel);
            if(font.Name!=family)throw new Exception("Missing "+family);
            string keys=face==6?"✦":face==5?"◈＋▢▤▣▦⚙◉↑↗✓◷▧▷⌨◌◆●□─×":face==3?"今天想做点什么？":face==2?"工作台新对话任务中心文件应用设置输入偏好AIOS":chars;
            foreach(char c in keys){
                if(face==4 && c>127)continue;
                g.Clear(Color.Black);
                int advance=size;
                if(face>=5){
                    g.ScaleTransform(size/24f,size/24f);Icon(g,c);g.ResetTransform();
                }else{
                    advance=(int)Math.Round(g.MeasureString(c.ToString(),font,100,fmt).Width);
                    float h=font.GetHeight(g);
                    g.DrawString(c.ToString(),font,Brushes.White,0,(size-h)/2+4,fmt);
                }
                if(face==1 && c<=126) advances.Write((byte)advance);
                int width=face>=5?size:advance+2,height=face>=5?size:size+8;
                output.Write((byte)face);output.Write((ushort)c);output.Write((byte)advance);
                output.Write((byte)width);output.Write((byte)height);
                for(int y=0;y<height;y++)for(int x=0;x<width;x+=2)
                    output.Write((byte)((bmp.GetPixel(x,y).R & 240) | (bmp.GetPixel(x+1,y).R>>4)));
            }
        }
    }
}
"@
$dir=Join-Path $PSScriptRoot '../src'
$text=[IO.File]::ReadAllText("$dir/cjk_glyphs.rs")+[IO.File]::ReadAllText("$dir/../user/workbench.rs")+[IO.File]::ReadAllText("$dir/../user/desktop.rs")
$text+=[IO.File]::ReadAllText("$dir/../user/dialog_alphabet.rs")+[IO.File]::ReadAllText("$dir/input/pinyin.rs")
$text+=[IO.File]::ReadAllText("$dir/../user/model_ui.rs")+[IO.File]::ReadAllText("$dir/../user/local_files.rs")
$keys= -join (@(32..126)+@([regex]::Matches($text,'[^\x00-\x7F]') | ForEach-Object { [int][char]$_.Value } | Sort-Object -Unique) | ForEach-Object {[char]$_})
[DesktopType]::Generate("$dir/desktop-type.bin",$keys)
