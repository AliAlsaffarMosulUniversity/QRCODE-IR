const fs=require("fs"),{Worker,isMainThread,workerData,parentPort}=require("worker_threads");
const m=process.argv[2]||workerData.m,norm=t=>t.trim().replace(/\r\n/g,"\n");
if(isMainThread){let o=[],n=2,d=0;for(let k=0;k<n;k++)new Worker(__filename,{workerData:{m,k,n}}).on("message",r=>{o.push(...r);if(++d==n){fs.writeFileSync(m+"/jsqr.json",JSON.stringify(o));console.log("jsqr done",o.length)}})}
else{const J0=require("../third_party/jsqr.cjs"),J=J0.default||J0,jobs=JSON.parse(fs.readFileSync(m+"/jobs.json")),rows=JSON.parse(fs.readFileSync(m+"/rows.json")),fd=fs.openSync(m+"/im.bin");let p=0,o=[];
jobs.forEach(([i,v,w,h],q)=>{const s=w*h;if(q%workerData.n==workerData.k){const b=Buffer.alloc(s);fs.readSync(fd,b,0,s,p);const a=new Uint8ClampedArray(s*4);for(let k=0;k<s;k++){a[4*k]=a[4*k+1]=a[4*k+2]=b[k];a[4*k+3]=255}
const t=performance.now();let r=null;try{r=J(a,w,h,{inversionAttempts:"attemptBoth"})}catch{}const e=performance.now()-t,x=r&&r.data?norm(r.data):"";o.push([i,v,x!==""&&x===norm(rows[i].truth),x!==""&&x!==norm(rows[i].truth),e,x])}p+=s});parentPort.postMessage(o)}
