'use strict';
(() => {
  const canvas = $('particles'), overlay = $('rig-lines'), region = $('motion');
  const pen = overlay.getContext('2d'), toggle = $('rig-toggle');
  const paints = [...region.querySelectorAll('[data-paint]')];
  const legend = region.querySelector('.cloud-scale');
  const tau = Math.PI * 2, clamp = (x, a, b) => Math.min(b, Math.max(a, x));
  const tracks = [
    {id:'01', actor:'p10', label:'冲刺跑位|Sprint', angle:-1.38, start:767, end:811, rate:.25},
    {id:'02', actor:'p6', label:'凌空抽射|Volley', angle:-1.05, start:104, end:122, duration:5.3},
    {id:'03', actor:'p14', label:'门将扑救|Save', angle:-2.75, start:128, end:148, duration:5.8}
  ];
  let actors, loading = false, visible = false, mode = 'speed', elapsed = 0;
  let yaw = 0, pitch = .12, drag, raf, lastDraw = 0, density = 1;
  const gl = canvas.getContext('webgl2', {alpha:true, antialias:true, preserveDrawingBuffer:true});
  const flat = gl ? null : canvas.getContext('2d');

  // Each take is a different skinned player. Vertices are in millimetres
  // relative to a fixed pitch origin; the rig and ball are in metres.
  async function loadActor(take) {
    const query = clipQuery(clips.find(c=>c.id===take.id));
    const read = async suffix => {
      const response = await fetch('replay/points/' + take.id + suffix + query);
      if (!response.ok) throw Error('Missing mesh asset ' + take.id + suffix);
      return suffix.endsWith('json') ? response.json() : response.arrayBuffer();
    };
    const [rig, buffer, ball] = await Promise.all([
      read('-rig.json'), read('-mesh.bin'), take.id === '01' ? null : read('.json')
    ]);
    const {count, faces} = rig.mesh, {frames, bones, first, moment, fps} = rig;
    const raw = new Int16Array(buffer);
    if (rig.actor !== take.actor || rig.id !== take.id || raw.length !== frames.length * count * 3 ||
        take.start < first || take.end > rig.last || faces.length % 3 || faces.some(i => i >= count) ||
        (ball && (ball.actor !== rig.actor || ball.frames.length !== frames.length)) ||
        frames.some((r,i) => r.frame !== first+i || (ball && ball.frames[i].frame !== r.frame))) {
      throw Error('Mismatched pose data ' + take.id);
    }
    // Keep all players centred horizontally. Keep absolute height, but
    // subtract pelvis velocity on *all* three axes for the speed field.
    const samples = frames.map((row,i) => {
      const packed = new Float32Array(count*4);
      const [x,y] = row.joints[0];
      for (let v=0; v<count; v++) {
        const j = (i*count+v)*3;
        packed[v*4] = raw[j]*.001-x;
        packed[v*4+1] = raw[j+1]*.001-y;
        packed[v*4+2] = raw[j+2]*.001;
      }
      const local = ([u,v,z]) => [u-x,v-y,z];
      return {packed, joints:row.joints.map(local), ball:ball && local(ball.frames[i].ball)};
    });
    // Keep the velocity window at ±80 ms for both 25 and 50 fps sources.
    const radius=Math.max(1,Math.round(.08*fps));
    samples.forEach(({packed},i) => {
      const a=Math.max(0,i-radius), b=Math.min(samples.length-1,i+radius);
      const lo=samples[a].packed, hi=samples[b].packed;
      const rise=samples[b].joints[0][2]-samples[a].joints[0][2];
      for (let j=0; j<packed.length; j+=4) {
        packed[j+3]=Math.hypot(hi[j]-lo[j],hi[j+1]-lo[j+1],hi[j+2]-lo[j+2]-rise)*fps/(b-a);
      }
    });
    return {...take, samples, first, moment, fps, bones, faces:new Uint16Array(faces),
      pose:new Float32Array(count*4), vertices:new Float32Array(faces.length*4)};
  }

  // Use the same 11 cm ball radius and twelve dark panels as the match viewer.
  function ballSurface() {
    const data=[];
    function sample(i,j) {
      const phi=Math.PI*(i/16-.5), theta=tau*j/32, r=Math.cos(phi);
      data.push(r*Math.cos(theta),r*Math.sin(theta),Math.sin(phi),0);
    }
    for (let i=0;i<16;i++) for (let j=0;j<32;j++) {
      sample(i,j);sample(i+1,j);sample(i+1,j+1);
      sample(i,j);sample(i+1,j+1);sample(i,j+1);
    }
    return new Float32Array(data);
  }

  // Draw real opaque triangles with depth testing. Screen-space derivatives
  // keep the wire the same thickness when the camera or viewport changes.
  function makeRenderer() {
    const program = gl.createProgram();
    function shader(kind,source) {
      const part = gl.createShader(kind);
      gl.shaderSource(part,'#version 300 es\nprecision highp float;\n'+source);
      gl.compileShader(part);
      if (!gl.getShaderParameter(part,gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(part));
      gl.attachShader(program,part);
      gl.deleteShader(part);
    }
    shader(gl.VERTEX_SHADER,`
      layout(location=0) in vec4 samplePoint;
      uniform mat3 camera;
      uniform vec4 layoutInfo;
      uniform vec4 ballPose;
      uniform bool heightMode;
      out vec3 barycentric, position, local;
      out float value;
      void main(){
        local=samplePoint.xyz;
        position = camera * (ballPose.w>0. ? ballPose.xyz+.11*local : local);
        gl_Position = vec4(layoutInfo.xy + position.xy * layoutInfo.zw, -position.z*.25, 1.);
        value = heightMode ? samplePoint.z*.5 : samplePoint.w*.2;
        int id = gl_VertexID % 3;
        barycentric = vec3(id==0, id==1, id==2);
      }`);
    shader(gl.FRAGMENT_SHADER,`
      in vec3 barycentric, position, local;
      uniform mat3 camera;
      uniform vec4 ballPose;
      in float value;
      uniform float wire;
      out vec4 frag;
      vec3 heat(float v){
        const vec3 colors[6]=vec3[6](vec3(.329,.529,1.),vec3(.106,.765,.988),
          vec3(.216,.94,.765),vec3(.792,.98,.298),vec3(1.,.671,.224),vec3(1.,.314,.341));
        float j=clamp(v*5.,0.,4.999);
        int k=int(j);return mix(colors[k],colors[k+1],fract(j));
      }
      void main(){
        vec3 light=normalize(vec3(-.46,.7,.58));
        if (ballPose.w>0.) {
          vec3 p=normalize(local), axis=abs(p);
          vec3 a=axis*.525731+axis.yzx*.850651;
          float panel=smoothstep(.910,.928,max(max(a.x,a.y),a.z));
          vec3 albedo=mix(vec3(.95,1.,.75),vec3(.035,.09,.085),panel);
          float shine=.62+.45*max(0.,dot(camera*p,light));
          frag=vec4(albedo*shine,ballPose.w);
          return;
        }
        vec3 n=normalize(cross(dFdx(position),dFdy(position)));
        float key=.28+.7*max(0.,dot(n,light));
        float rim=pow(1.-abs(n.z),2.);
        vec3 hue=heat(value);
        vec3 surface=hue*key + vec3(.17,.36,.43)*rim;
        vec3 edges=smoothstep(vec3(0.), fwidth(barycentric)*wire, barycentric);
        float ink=1.-min(edges.x,min(edges.y,edges.z));
        // Damp unresolved subpixel facets at fingers and around the face.
        float fine=1.-smoothstep(.45,1.9,max(fwidth(barycentric.x),max(fwidth(barycentric.y),fwidth(barycentric.z))));
        vec3 line=mix(hue,vec3(.82,1.,.96),.68);
        frag=vec4(mix(surface,line,ink*.56*fine),1.);
      }`);
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program,gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program));
    gl.useProgram(program);
    const loc = name => gl.getUniformLocation(program,name);
    const camera = loc('camera'), layout = loc('layoutInfo'), heightMode = loc('heightMode'), wire=loc('wire');
    const ballPose=loc('ballPose'), sphere=ballSurface();
    const buffer=gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER,buffer);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0,4,gl.FLOAT,false,0,0);
    gl.enable(gl.DEPTH_TEST);
    gl.blendFuncSeparate(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA,gl.ONE,gl.ONE_MINUS_SRC_ALPHA);
    gl.clearColor(0,0,0,0);
    return ({pose,faces,vertices}, view) => {
      for (let j=0; j<faces.length; j++) {
        const src=faces[j]*4, dst=j*4;
        vertices[dst]=pose[src];vertices[dst+1]=pose[src+1];
        vertices[dst+2]=pose[src+2];vertices[dst+3]=pose[src+3];
      }
      const {matrix,x,y,scale,w,h} = view;
      gl.bufferData(gl.ARRAY_BUFFER,vertices,gl.STREAM_DRAW);
      gl.uniformMatrix3fv(camera,false,matrix);
      gl.uniform4f(layout,2*x/w-1,1-2*y/h,2*scale/w,2*scale/h);
      gl.uniform1i(heightMode,mode==='height');
      gl.uniform1f(wire,clamp(scale/160,.54,1.05)*density);
      gl.uniform4f(ballPose,0,0,0,0);
      gl.drawArrays(gl.TRIANGLES,0,faces.length);
      if (view.ballOpacity>0) {
        gl.enable(gl.BLEND);
        gl.bufferData(gl.ARRAY_BUFFER,sphere,gl.STREAM_DRAW);
        gl.uniform4f(ballPose,...view.ball,view.ballOpacity);
        gl.drawArrays(gl.TRIANGLES,0,sphere.length/4);
        gl.disable(gl.BLEND);
      }
    };
  }

  function project({matrix:m,x,y,scale:s},u,v,z) {
    return [x+s*(m[0]*u+m[3]*v), y-s*(m[1]*u+m[4]*v+m[7]*z), m[2]*u+m[5]*v+m[8]*z];
  }

  // On machines with WebGL disabled, draw the identical mesh back to front.
  function drawCPU({pose,faces},view) {
    const colours=['#5087ff','#19c3fc','#37f0c3','#cafa4c','#ffab39','#ff5057'];
    const projected=[];
    for (let i=0;i<pose.length;i+=4) {
      projected.push([...project(view,pose[i],pose[i+1],pose[i+2]),
        mode==='height'?pose[i+2]/2:pose[i+3]/5]);
    }
    const tris=[];
    for (let i=0; i<faces.length; i+=3) {
      const a=projected[faces[i]], b=projected[faces[i+1]], c=projected[faces[i+2]];
      tris.push([a[2]+b[2]+c[2],a,b,c]);
    }
    flat.lineWidth=.5;
    flat.strokeStyle='#c9ffff90';
    for(const [,a,b,c] of tris.sort((u,v)=>u[0]-v[0])) {
      flat.beginPath();flat.moveTo(a[0],a[1]);flat.lineTo(b[0],b[1]);flat.lineTo(c[0],c[1]);flat.closePath();
      flat.fillStyle=colours[clamp(Math.round((a[3]+b[3]+c[3])*5/3),0,5)];
      flat.fill(); flat.stroke();
    }
  }
  let surface = gl ? makeRenderer() : drawCPU;
  function rig(actor,view,a,b,f) {
    const {x,y,scale:s,small,labelY} = view;
    const mix=(u,v) => u+(v-u)*f;
    const blend=(p,q) => p.map((v,j)=>mix(v,q[j]));
    const uiScale=clamp(s/160,.58,1.22);
    pen.save();
    // A grounded footprint keeps the pitch plane legible as the camera turns.
    pen.beginPath();
    pen.ellipse(x,y,s*.63,s*(.065+Math.abs(Math.sin(pitch))*.24),0,0,tau);
    pen.strokeStyle='#56cabe66';pen.lineWidth=.85;pen.stroke();
    const glow=pen.createRadialGradient(x,y,0,x,y,.64*s);
    glow.addColorStop(0,'#50eacb2f');glow.addColorStop(1,'#2acbb407');
    pen.fillStyle=glow;pen.fill();
    pen.beginPath();
    for(const sign of [-1,1]) {
      pen.moveTo(x+sign*.555*s,y);
      pen.lineTo(x+sign*.67*s,y);
    }
    pen.strokeStyle='#74decaac';pen.lineWidth=1;pen.stroke();
    if (flat && view.ballOpacity>0) {
      const [bx,by]=project(view,...view.ball);
      pen.save();pen.globalAlpha=view.ballOpacity;
      pen.beginPath();pen.arc(bx,by,.11*s,0,tau);
      pen.fillStyle='#efffbc';pen.fill();pen.restore();
    }
    if (toggle.getAttribute('aria-pressed')==='true') {
      const joints=a.joints.map((p,j)=>project(view,...blend(p,b.joints[j])));
      pen.lineJoin='round';pen.lineCap='round';pen.beginPath();
      for (const [u,v] of actor.bones) {
        pen.moveTo(joints[u][0],joints[u][1]);pen.lineTo(joints[v][0],joints[v][1]);
      }
      pen.strokeStyle='#031d22e8';pen.lineWidth=4*uiScale;pen.stroke();
      pen.strokeStyle='#e1fff7';pen.lineWidth=1.6*uiScale;pen.stroke();
      for (const j of [0,1,2,4,5,7,8,10,11,12,15,16,17,18,19,20,21]) {
        const [jx,jy]=joints[j];
        pen.beginPath();pen.arc(jx,jy,(j===10||j===11?2.45:3.75)*uiScale,0,tau);
        pen.fillStyle='#dbff52';pen.fill();pen.lineWidth=1.45*uiScale;pen.strokeStyle='#092429';pen.stroke();
      }
    }
    pen.font='600 '+(small?11:14)+'px Inter, system-ui, sans-serif';
    pen.textAlign='center';pen.textBaseline='middle';
    pen.fillStyle='#d6ece9';pen.fillText(t(actor.label),x,labelY);
    pen.restore();
  }

  function layout(actor,i,spin,legendBottom) {
    const w=canvas.clientWidth,h=canvas.clientHeight;
    const small=w<590, stacked=small && h/w>1.02;
    const cols=stacked?2:3, rows=stacked?2:1, cell=w/cols;
    const top=Math.max(legendBottom+5,small?65:Math.min(85,h*.185)), bottom=small?48:55;
    const room=(h-top-bottom)/rows;
    const row=Math.floor(i/cols), x=row?w*.5:cell*(i+.5);
    const labelY=top+(row+1)*room-(small?9:14);
    const scale=Math.min(cell*.495, (room-(small?31:48))/1.83);
    const y=labelY-(small?23:33)-scale*.075;
    const c=Math.cos(actor.angle+spin),s=Math.sin(actor.angle+spin),p=Math.sin(pitch),q=Math.cos(pitch);
    return {x,y,w,h,halfWidth:cell*.5,scale,small,labelY,
            matrix:[-s,-c*p,c*q, c,-s*p,s*q, 0,q,p]};
  }

  function draw() {
    if (!actors || !canvas.width || !canvas.height) return;
    pen.clearRect(0,0,canvas.clientWidth,canvas.clientHeight);
    if (gl) {
      gl.viewport(0,0,canvas.width,canvas.height);
      gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
    } else flat.clearRect(0,0,canvas.clientWidth,canvas.clientHeight);
    const spin=yaw+.31*Math.sin(elapsed*.42);
    // The speed legend wraps to two lines at some tablet and phone widths.
    const legendBottom=legend.parentElement.offsetTop+legend.offsetHeight;
    const ids=[];
    actors.forEach((actor,i) => {
      const {start,end,duration,rate,moment,first,samples,pose,fps}=actor;
      // The sprint loops between matching strides at a constant source rate.
      // The volley and save still slow around contact.
      let frame;
      if (rate) {
        frame=start+(moment-start+elapsed*fps*rate)%(end-start);
      } else {
        const phase=2*((elapsed/duration+.5)%1)-1;
        const travel=phase*(.32+.68*phase*phase);
        frame=moment+travel*(phase<0?moment-start:end-moment);
      }
      const k=Math.floor(frame)-first, f=frame-Math.floor(frame);
      const a=samples[k],b=samples[Math.min(k+1,samples.length-1)];
      for (let j=0;j<pose.length;j++) pose[j]=a.packed[j]+f*(b.packed[j]-a.packed[j]);
      const view=layout(actor,i,spin,legendBottom);
      if (a.ball && b.ball) {
        view.ball=a.ball.map((v,j)=>v+(b.ball[j]-v)*f);
        const [bx,by]=project(view,...view.ball);
        const r=view.scale*.11;
        const room=Math.min(view.halfWidth-Math.abs(bx-view.x),view.labelY-by-10,by);
        view.ballOpacity=clamp((room-r)/r,0,1)*
          clamp((1.85-Math.hypot(view.ball[0],view.ball[1]))/.45,0,1);
      }
      surface(actor,view);
      rig(actor,view,a,b,f);
      ids.push(Math.round(frame));
    });
    canvas.dataset.frame=String(ids[1]);
    canvas.dataset.frames=ids.join(',');
  }
  function ui() {
    $('colour-title').textContent=t(mode==='speed'?'相对身体中心的速度|Speed relative to body':'距地高度|Height above pitch');
    $('upper-limit').textContent=mode==='speed'?'5+ m/s':'2+ m';
    for (const button of paints) button.setAttribute('aria-pressed',String(button.dataset.paint===mode));
    draw();
  }
  function tick(now) {
    if (!visible || document.hidden || !actors) return;
    if (!lastDraw || now-lastDraw >= (gl?30:64)) {
      if (lastDraw) elapsed+=Math.min(.1,(now-lastDraw)/1000);
      lastDraw=now;
      draw();
    }
    raf=requestAnimationFrame(tick);
  }
  function resume() {
    cancelAnimationFrame(raf);lastDraw=0;
    if (visible && !document.hidden && actors) raf=requestAnimationFrame(tick);
  }
  async function start() {
    loading=true;
    region.setAttribute('aria-busy','true');
    $('mc-error').hidden=true;
    try {
      actors=await Promise.all(tracks.map(loadActor));
      ui();resume();
    } catch(error) {
      $('mc-error').hidden=false;
      console.warn('Mesh playback unavailable',error);
    } finally {
      region.removeAttribute('aria-busy');
      loading=false;
    }
  }
  for (const button of paints) button.onclick=()=>{mode=button.dataset.paint;ui();};
  toggle.onclick=()=>{
    toggle.setAttribute('aria-pressed',String(toggle.getAttribute('aria-pressed')!=='true'));
    draw();
  };
  $('mc-reset').onclick=()=>{yaw=0;pitch=.12;elapsed=0;draw();};
  canvas.onpointerdown=e=>{
    drag=[e.clientX,e.clientY,yaw,pitch];
    canvas.setPointerCapture(e.pointerId);
  };
  canvas.onpointermove=e=>{
    if (!drag) return;
    yaw=drag[2]+(e.clientX-drag[0])*tau/Math.min(canvas.clientWidth,700);
    pitch=clamp(drag[3]+(e.clientY-drag[1])*2/canvas.clientHeight,-.34,1.03);
    draw();
  };
  canvas.onlostpointercapture=()=>{drag=null;};
  canvas.onkeydown=e=>{
    const delta={ArrowLeft:[-.16,0],ArrowRight:[.16,0],ArrowUp:[0,.1],ArrowDown:[0,-.1]}[e.key];
    if (!delta) return;
    e.preventDefault();yaw+=delta[0];pitch=clamp(pitch+delta[1],-.34,1.03);draw();
  };
  canvas.addEventListener('webglcontextlost',e=>{e.preventDefault();cancelAnimationFrame(raf);});
  canvas.addEventListener('webglcontextrestored',()=>{surface=makeRenderer();resume();});
  new ResizeObserver(()=>{
    density=clamp(devicePixelRatio,1.5,2);
    overlay.width=canvas.width=Math.round(canvas.clientWidth*density);
    overlay.height=canvas.height=Math.round(canvas.clientHeight*density);
    pen.setTransform(density,0,0,density,0,0);
    if (flat) flat.setTransform(density,0,0,density,0,0);
    draw();
  }).observe(canvas);
  new IntersectionObserver(([entry])=>{
    visible=entry.isIntersecting;
    if (visible && !actors && !loading) start();
    else resume();
  }).observe(region);
  new MutationObserver(ui).observe(document.documentElement,{attributes:true,attributeFilter:['lang']});
  document.addEventListener('visibilitychange',resume);
  ui();
})();
