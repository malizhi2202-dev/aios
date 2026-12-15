# Additional directly indexed Noto Sans SC glyphs for free-form model answers.
$ErrorActionPreference='Stop'
Add-Type -AssemblyName System.Drawing
Add-Type -ReferencedAssemblies System.Drawing.Common,System.Drawing.Primitives,System.Private.Windows.Core,System.Private.Windows.GdiPlus,System.Drawing -TypeDefinition @"
using System;
using System.Drawing;
using System.Drawing.Text;
using System.IO;
public class QwenFont {
    public static void Generate(string path) {
        using var font = new Font("Noto Sans SC",16,FontStyle.Regular,GraphicsUnit.Pixel);
        if(font.Name!="Noto Sans SC")throw new Exception("Missing Noto Sans SC");
        using var bmp = new Bitmap(18,24);
        using var g = Graphics.FromImage(bmp);
        using var fmt = StringFormat.GenericTypographic;
        g.TextRenderingHint=TextRenderingHint.AntiAliasGridFit;
        float top=(16-font.GetHeight(g))/2+4;
        using var output = new BinaryWriter(File.Create(path));
        foreach(var range in new[]{(0x4e00,0x9fff),(0x3000,0x303f),(0xff00,0xffef)}){
            for(int i=range.Item1;i<=range.Item2;i++){
                g.Clear(Color.Black);
                g.DrawString(((char)i).ToString(),font,Brushes.White,0,top,fmt);
                for(int y=0;y<24;y++)for(int x=0;x<18;x+=2)
                    output.Write((byte)((bmp.GetPixel(x,y).R & 240) | (bmp.GetPixel(x+1,y).R>>4)));
            }
        }
    }
}
"@
[QwenFont]::Generate((Join-Path $PSScriptRoot '../src/qwen-cjk.bin'))
