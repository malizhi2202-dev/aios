const fs=require('fs'); for(const name of ['long-control','long-guided']){
 const {all,requests}=JSON.parse(fs.readFileSync(__dirname+'/'+name+'.json'));
 const [time,average,example]=requests;
 const data=JSON.parse(example.text.split('```json')[1].split('```')[0]);
 if(!data.people.every(x=>typeof x.postal_code==='string' && x.postal_code.length))throw Error('missing postal_code');
 console.log(name,JSON.stringify({tps:all.decode_tps,stops:requests.map(r=>[r.id,r.output,r.stop]),people:data.people.length,average:average.text.includes('22')}));
}
