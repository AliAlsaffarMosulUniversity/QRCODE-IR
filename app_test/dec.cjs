// node app_test/dec.cjs APP_DIR TMP : decodes TMP/im.bin (grey or RGB) with the reader and settings of QR-IRAQ, commit 9930524
const fs=require("fs"),[,,A,T]=process.argv;
const Z=new Function(fs.readFileSync(A+"/zxing.js","utf8")+";return ZXingWASM")();
const FORMATS=["QRCode","MicroQRCode","DataMatrix","Aztec","PDF417","EAN13","EAN8","UPCA","UPCE","Code128","Code39","ITF"];
(async()=>{
  const b=fs.readFileSync(A+"/zxing_reader.wasm");await Z.prepareZXingModule({overrides:{wasmBinary:b.buffer.slice(b.byteOffset,b.byteOffset+b.length)},fireImmediately:true});
  const J=JSON.parse(fs.readFileSync(T+"/jobs.json")),fd=fs.openSync(T+"/im.bin"),out=[];let p=0;
  for(const [w,h,c] of J){const s=Buffer.alloc(w*h*c);fs.readSync(fd,s,0,s.length,p);p+=s.length;const d=new Uint8ClampedArray(w*h*4);
    for(let i=0;i<w*h;i++){for(let k=0;k<3;k++)d[4*i+k]=s[c*i+(c===3?k:0)];d[4*i+3]=255}
    const r=await Z.readBarcodes({data:d,width:w,height:h,colorSpace:"srgb"},{formats:FORMATS,tryHarder:true,maxNumberOfSymbols:1,textMode:"Plain"});
    out.push(r.filter(x=>x.isValid&&x.text).map(x=>[x.text,x.format]))}
  fs.writeFileSync(T+"/out.json",JSON.stringify(out))})();
