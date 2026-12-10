const assert=require('node:assert/strict'), fs=require('node:fs'),vm=require('node:vm'),crypto=require('node:crypto'),path=require('node:path');
const root=path.join(__dirname,'..','docs');
const source=fs.readFileSync(path.join(root,'cvnss-converter.js'));
assert.equal(crypto.createHash('sha256').update(source).digest('hex'),'8137cdf0949444f5e7cec215befc9391d768701c9dafc5f93adcf3d0e58ba708');
const c=require(path.join(root,'cvnss-converter.js'));assert.equal(c.selfTest().ok,true);assert.equal(c.selfTest().tests,23);assert.equal(c.fromCqn('Xin chào, tôi yêu tiếng Việt.').cvss,'Xin chaol, toiy iwy tizb Vidf.');
const studio=fs.readFileSync(path.join(root,'studio.js'),'utf8');new vm.Script(studio);new vm.Script(fs.readFileSync(path.join(root,'sw.js'),'utf8'));
const trit=studio.slice(studio.indexOf('function trit('),studio.indexOf('function convert('));const context=vm.createContext({});vm.runInContext(trit,context);
const symbols='abcdefghijklmnopqrstuvwxyz ';for(let i=0;i<27;i++){const t=context.trit(symbols[i]).split('').map(v=>v==='−'?-1:v==='+'?1:0);assert.deepEqual(t,[Math.floor(i/9)-1,Math.floor(i/3)%3-1,i%3-1])}
const w=vm.createContext({self:{}});vm.runInContext(fs.readFileSync(path.join(root,'asr-worker.js'),'utf8'),w);for(const n of [1,3200,240000,240001,960001]){let spans=w.spans(new Float32Array(n));assert.equal(spans[0][0],0);assert.equal(spans.at(-1)[1],n);spans.forEach(([a,b],i)=>{assert(b>a&&b-a<=240000);if(i)assert.equal(a,spans[i-1][1])})}
console.log('PASS: converter hash, 23 internal tests, 27 trit IDs, segment continuity, JS syntax');