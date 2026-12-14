import React, { useEffect, useRef } from 'react';
import * as THREE from 'three';

export default function SpatialBackdrop({ dimmed, dark }: { dimmed: boolean; dark: boolean }) {
  const hostRef = useRef<HTMLDivElement>(null);
  const dimmedRef = useRef(dimmed);
  const darkRef = useRef(dark);
  dimmedRef.current = dimmed;
  darkRef.current = dark;

  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;
    const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ alpha: true, antialias: true, powerPreference: 'default' });
    } catch {
      return;
    }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setClearColor(0x000000, 0);
    host.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    scene.fog = new THREE.FogExp2(darkRef.current ? 0x18181b : 0xfbfbfa, 0.075);

    const camera = new THREE.PerspectiveCamera(48, 1, 0.1, 80);
    camera.position.set(0, 0.45, 7.2);

    const world = new THREE.Group();
    scene.add(world);

    const disposables: Array<{ dispose: () => void }> = [];

    // 1. Futuristic Perspective Horizon Grid (subtle spatial floor)
    const gridSize = 26;
    const gridDivs = 36;
    const gridGeo = new THREE.BufferGeometry();
    const gridVerts: number[] = [];
    const half = gridSize / 2;
    const step = gridSize / gridDivs;
    for (let i = 0; i <= gridDivs; i += 1) {
      const p = -half + i * step;
      gridVerts.push(-half, -2.6, p, half, -2.6, p);
      gridVerts.push(p, -2.6, -half, p, -2.6, half);
    }
    gridGeo.setAttribute('position', new THREE.Float32BufferAttribute(gridVerts, 3));
    const gridMat = new THREE.LineBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.08,
      blending: THREE.AdditiveBlending,
    });
    const gridMesh = new THREE.LineSegments(gridGeo, gridMat);
    scene.add(gridMesh);
    disposables.push(gridGeo, gridMat);

    // 2. Dual Counter-Rotating Geodesic Lattice Shells (EdgesGeometry for crisp sci-fi facets)
    const innerIco = new THREE.IcosahedronGeometry(1.15, 1);
    const innerEdgesGeo = new THREE.EdgesGeometry(innerIco);
    const innerEdgesMat = new THREE.LineBasicMaterial({
      color: 0x22d3ee,
      transparent: true,
      opacity: 0.28,
      blending: THREE.AdditiveBlending,
    });
    const innerLattice = new THREE.LineSegments(innerEdgesGeo, innerEdgesMat);
    world.add(innerLattice);
    disposables.push(innerIco, innerEdgesGeo, innerEdgesMat);

    const outerIco = new THREE.IcosahedronGeometry(1.95, 2);
    const outerEdgesGeo = new THREE.EdgesGeometry(outerIco);
    const outerEdgesMat = new THREE.LineBasicMaterial({
      color: 0x6366f1,
      transparent: true,
      opacity: 0.16,
      blending: THREE.AdditiveBlending,
    });
    const outerLattice = new THREE.LineSegments(outerEdgesGeo, outerEdgesMat);
    world.add(outerLattice);
    disposables.push(outerIco, outerEdgesGeo, outerEdgesMat);

    // 3. Segmented 3D HUD Orbital Arcs (asymmetric sci-fi telemetry rings)
    const hudArcs: Array<{ mesh: THREE.Mesh; speedX: number; speedY: number; speedZ: number; baseOp: number; mat: THREE.MeshBasicMaterial }> = [];
    const arcSpecs = [
      { r: 2.35, tube: 0.014, arc: Math.PI * 0.72, color: 0x22d3ee, op: 0.42, rx: 1.05, ry: 0.3, rz: 0.1, sx: 0.05, sy: 0.22, sz: 0.08 },
      { r: 2.35, tube: 0.014, arc: Math.PI * 0.55, color: 0x6366f1, op: 0.36, rx: 1.05, ry: 0.3, rz: Math.PI + 0.4, sx: 0.05, sy: 0.22, sz: 0.08 },
      { r: 2.85, tube: 0.011, arc: Math.PI * 1.15, color: 0xa855f7, op: 0.28, rx: -0.78, ry: 0.55, rz: 0.6, sx: -0.04, sy: -0.16, sz: 0.06 },
      { r: 3.45, tube: 0.010, arc: Math.PI * 0.45, color: 0x38bdf8, op: 0.32, rx: 0.42, ry: -0.85, rz: 1.2, sx: 0.03, sy: 0.14, sz: -0.09 },
      { r: 3.45, tube: 0.010, arc: Math.PI * 0.38, color: 0x818cf8, op: 0.28, rx: 0.42, ry: -0.85, rz: 4.1, sx: 0.03, sy: 0.14, sz: -0.09 },
      { r: 4.15, tube: 0.008, arc: Math.PI * 0.85, color: 0x22d3ee, op: 0.20, rx: -0.25, ry: 0.2, rz: 0.0, sx: 0.02, sy: -0.09, sz: 0.04 },
    ];
    for (const s of arcSpecs) {
      const geo = new THREE.TorusGeometry(s.r, s.tube, 8, 84, s.arc);
      const mat = new THREE.MeshBasicMaterial({
        color: s.color,
        transparent: true,
        opacity: s.op,
        blending: THREE.AdditiveBlending,
      });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.rotation.set(s.rx, s.ry, s.rz);
      world.add(mesh);
      hudArcs.push({ mesh, speedX: s.sx, speedY: s.sy, speedZ: s.sz, baseOp: s.op, mat });
      disposables.push(geo, mat);
    }

    // 4. Precision Radial HUD Tick Ring (120 degree ticks)
    const tickCount = 120;
    const tickVerts = new Float32Array(tickCount * 6);
    for (let i = 0; i < tickCount; i += 1) {
      const a = (i / tickCount) * Math.PI * 2;
      const major = i % 10 === 0;
      const r1 = major ? 3.72 : 3.82;
      const r2 = 3.92;
      tickVerts[i * 6 + 0] = Math.cos(a) * r1;
      tickVerts[i * 6 + 1] = Math.sin(a) * r1;
      tickVerts[i * 6 + 2] = 0;
      tickVerts[i * 6 + 3] = Math.cos(a) * r2;
      tickVerts[i * 6 + 4] = Math.sin(a) * r2;
      tickVerts[i * 6 + 5] = 0;
    }
    const tickGeo = new THREE.BufferGeometry();
    tickGeo.setAttribute('position', new THREE.BufferAttribute(tickVerts, 3));
    const tickMat = new THREE.LineBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.24,
      blending: THREE.AdditiveBlending,
    });
    const tickRing = new THREE.LineSegments(tickGeo, tickMat);
    tickRing.rotation.x = 0.28;
    world.add(tickRing);
    disposables.push(tickGeo, tickMat);

    // 5. Dynamic Live 3D Synaptic Plexus (drifting nodes with real-time proximity links)
    const plexusCount = 110;
    const plexusData = Array.from({ length: plexusCount }, (_, i) => {
      const phi = Math.acos(1 - 2 * ((i + 0.5) / plexusCount));
      const theta = Math.PI * (1 + Math.sqrt(5)) * i;
      const rad = 2.0 + ((i * 37) % 100) / 45;
      return {
        base: new THREE.Vector3(
          rad * Math.sin(phi) * Math.cos(theta),
          rad * Math.sin(phi) * Math.sin(theta) * 0.72,
          rad * Math.cos(phi)
        ),
        pos: new THREE.Vector3(),
        speed: 0.4 + ((i * 19) % 100) / 150,
        phase: i * 0.71,
      };
    });

    const maxLines = plexusCount * 6;
    const linePos = new Float32Array(maxLines * 6);
    const plexusLineGeo = new THREE.BufferGeometry();
    plexusLineGeo.setAttribute('position', new THREE.BufferAttribute(linePos, 3));
    const plexusLineMat = new THREE.LineBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.22,
      blending: THREE.AdditiveBlending,
    });
    const plexusLines = new THREE.LineSegments(plexusLineGeo, plexusLineMat);
    world.add(plexusLines);
    disposables.push(plexusLineGeo, plexusLineMat);

    // 6. Custom GLSL Glowing Particle Field (1,800 circular soft-glow motes)
    const moteCount = 1800;
    const motePos = new Float32Array(moteCount * 3);
    const moteCol = new Float32Array(moteCount * 3);
    const moteSize = new Float32Array(moteCount);
    const cCyan = new THREE.Color(0x22d3ee);
    const cIndigo = new THREE.Color(0x6366f1);
    const cViolet = new THREE.Color(0xa855f7);

    for (let i = 0; i < moteCount; i += 1) {
      motePos[i * 3 + 0] = (((i * 197) % 1000) / 1000 - 0.5) * 16.0;
      motePos[i * 3 + 1] = (((i * 313) % 1000) / 1000 - 0.5) * 10.0;
      motePos[i * 3 + 2] = (((i * 521) % 1000) / 1000 - 0.5) * 10.0 - 1.5;
      const mc = i % 3 === 0 ? cCyan : i % 2 === 0 ? cIndigo : cViolet;
      moteCol[i * 3 + 0] = mc.r;
      moteCol[i * 3 + 1] = mc.g;
      moteCol[i * 3 + 2] = mc.b;
      moteSize[i] = 1.6 + (i % 5) * 0.55;
    }
    const moteGeo = new THREE.BufferGeometry();
    moteGeo.setAttribute('position', new THREE.BufferAttribute(motePos, 3));
    moteGeo.setAttribute('aColor', new THREE.BufferAttribute(moteCol, 3));
    moteGeo.setAttribute('aSize', new THREE.BufferAttribute(moteSize, 1));

    const moteMat = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      uniforms: {
        uTime: { value: 0 },
        uOpacity: { value: 0.55 },
        uPixelRatio: { value: renderer.getPixelRatio() },
      },
      vertexShader: `
        attribute vec3 aColor;
        attribute float aSize;
        varying vec3 vColor;
        varying float vAlpha;
        uniform float uTime;
        uniform float uPixelRatio;
        void main() {
          vColor = aColor;
          vec3 p = position;
          p.y += sin(uTime * 0.6 + position.x * 0.8) * 0.12;
          vec4 mvPosition = modelViewMatrix * vec4(p, 1.0);
          gl_PointSize = aSize * uPixelRatio * (16.0 / max(1.0, -mvPosition.z));
          vAlpha = 0.45 + 0.55 * sin(uTime * 1.4 + position.x + position.z);
          gl_Position = projectionMatrix * mvPosition;
        }`,
      fragmentShader: `
        varying vec3 vColor;
        varying float vAlpha;
        uniform float uOpacity;
        void main() {
          float d = length(gl_PointCoord - vec2(0.5));
          if (d > 0.5) discard;
          float glow = exp(-d * d * 11.0);
          gl_FragColor = vec4(vColor, glow * vAlpha * uOpacity);
        }`,
    });
    const motes = new THREE.Points(moteGeo, moteMat);
    scene.add(motes);
    disposables.push(moteGeo, moteMat);

    const resize = () => {
      const bounds = host.getBoundingClientRect();
      const w = Math.max(1, bounds.width);
      const h = Math.max(1, bounds.height);
      renderer.setSize(w, h, false);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
    };

    let frame = 0;
    let pointerX = 0;
    let pointerY = 0;
    let smoothX = 0;
    let smoothY = 0;
    let currentDim = dimmedRef.current ? 0.30 : 1.0;

    const animate = (now: number) => {
      if (!host.isConnected) return;
      const t = reducedMotion.matches ? 1.0 : now * 0.001;
      smoothX += (pointerX - smoothX) * 0.045;
      smoothY += (pointerY - smoothY) * 0.045;

      const targetDim = dimmedRef.current ? 0.30 : 1.0;
      currentDim += (targetDim - currentDim) * 0.06;
      const isDark = darkRef.current;
      const blend = isDark ? THREE.AdditiveBlending : THREE.NormalBlending;
      const master = currentDim * (isDark ? 1.0 : 0.42);

      if (scene.fog instanceof THREE.FogExp2) {
        scene.fog.color.setHex(isDark ? 0x18181b : 0xfbfbfa);
      }

      gridMat.blending = blend;
      gridMat.opacity = 0.09 * master;
      innerEdgesMat.blending = blend;
      innerEdgesMat.opacity = 0.28 * master;
      outerEdgesMat.blending = blend;
      outerEdgesMat.opacity = 0.16 * master;
      tickMat.blending = blend;
      tickMat.opacity = 0.24 * master;
      plexusLineMat.blending = blend;
      plexusLineMat.opacity = 0.20 * master;
      moteMat.blending = blend;
      moteMat.uniforms.uTime.value = t;
      moteMat.uniforms.uOpacity.value = 0.60 * master;

      innerLattice.rotation.y = t * 0.18;
      innerLattice.rotation.x = t * 0.11;
      outerLattice.rotation.y = -t * 0.10;
      outerLattice.rotation.z = t * 0.07;
      tickRing.rotation.z = -t * 0.05;
      motes.rotation.y = t * 0.015;

      for (const a of hudArcs) {
        a.mat.blending = blend;
        a.mat.opacity = a.baseOp * master;
        a.mesh.rotation.x += a.speedX * 0.01;
        a.mesh.rotation.y += a.speedY * 0.01;
        a.mesh.rotation.z += a.speedZ * 0.01;
      }

      // Update dynamic 3D synaptic plexus connections
      for (let i = 0; i < plexusCount; i += 1) {
        const d = plexusData[i];
        d.pos.set(
          d.base.x + Math.sin(t * d.speed + d.phase) * 0.25,
          d.base.y + Math.cos(t * d.speed * 0.8 + d.phase) * 0.22,
          d.base.z + Math.sin(t * d.speed * 0.6 - d.phase) * 0.25
        );
      }
      let segIdx = 0;
      const thresholdSq = 1.45 * 1.45;
      for (let i = 0; i < plexusCount && segIdx < maxLines; i += 1) {
        const a = plexusData[i].pos;
        for (let j = i + 1; j < plexusCount && segIdx < maxLines; j += 1) {
          const b = plexusData[j].pos;
          if (a.distanceToSquared(b) < thresholdSq) {
            const off = segIdx * 6;
            linePos[off + 0] = a.x; linePos[off + 1] = a.y; linePos[off + 2] = a.z;
            linePos[off + 3] = b.x; linePos[off + 4] = b.y; linePos[off + 5] = b.z;
            segIdx += 1;
          }
        }
      }
      plexusLineGeo.setDrawRange(0, segIdx * 2);
      (plexusLineGeo.attributes.position as THREE.BufferAttribute).needsUpdate = true;

      camera.position.x = smoothX * 0.65 + Math.sin(t * 0.16) * 0.22;
      camera.position.y = -smoothY * 0.40 + 0.42 + Math.cos(t * 0.13) * 0.14;
      camera.lookAt(0, -0.15, 0);

      renderer.render(scene, camera);
      if (!reducedMotion.matches && !document.hidden) frame = window.requestAnimationFrame(animate);
    };

    const onPointerMove = (e: PointerEvent) => {
      const r = host.getBoundingClientRect();
      if (r.width > 0 && r.height > 0) {
        pointerX = ((e.clientX - r.left) / r.width - 0.5) * 2;
        pointerY = ((e.clientY - r.top) / r.height - 0.5) * 2;
      }
    };
    const restart = () => { resize(); window.cancelAnimationFrame(frame); animate(performance.now()); };
    const observer = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(restart) : null;
    observer?.observe(host);
    window.addEventListener('pointermove', onPointerMove, { passive: true });
    window.addEventListener('resize', restart);
    document.addEventListener('visibilitychange', restart);
    reducedMotion.addEventListener?.('change', restart);
    restart();

    return () => {
      window.cancelAnimationFrame(frame);
      observer?.disconnect();
      window.removeEventListener('pointermove', onPointerMove);
      window.removeEventListener('resize', restart);
      document.removeEventListener('visibilitychange', restart);
      reducedMotion.removeEventListener?.('change', restart);
      renderer.dispose();
      for (const d of disposables) d.dispose();
      if (renderer.domElement.parentNode === host) host.removeChild(renderer.domElement);
    };
  }, []);
  return <div ref={hostRef} className="spatial-backdrop" aria-hidden="true" />;
}
