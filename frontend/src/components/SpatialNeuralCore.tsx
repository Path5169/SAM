import React, { useEffect, useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import { AlertTriangle, RotateCcw, X, ZoomIn, ZoomOut } from 'lucide-react';
import type { CognitiveEdge, CognitiveNode, EdgePulse, NodeStatus } from '../types';

interface Props {
  nodes: CognitiveNode[];
  edges: CognitiveEdge[];
  pulses: EdgePulse[];
  selectedNodeId: string | null;
  onSelectNode: (id: string | null) => void;
}

const NODE_POSITIONS_3D: Record<string, [number, number, number]> = {
  cognitive_core: [0, 0.05, 0],
  working_memory: [0, 2.05, -0.65],
  perception: [-2.35, 1.2, 0.75],
  llm_gateway: [2.35, 1.2, 0.55],
  integrations: [-2.45, -0.25, -0.55],
  voice: [1.65, -0.15, 1.15],
  notifications: [2.35, -0.45, -0.65],
  executive: [-1.85, -1.65, 0.55],
  tool_registry: [0, -2.05, -0.45],
  security: [1.9, -1.65, 0.45],
};

const STATUS_HEX: Record<NodeStatus, number> = {
  idle: 0x7d8998,
  processing: 0xd6a15c,
  waiting: 0xe0ad59,
  completed: 0x78c99d,
  error: 0xdf7772,
  interrupted: 0xb86d68,
};

function createNodeGeometry(node: CognitiveNode): THREE.BufferGeometry {
  if (node.id === 'cognitive_core') return new THREE.IcosahedronGeometry(0.42, 3);
  if (node.group === 'cognition') return new THREE.SphereGeometry(0.26, 32, 22);
  if (node.group === 'execution') return new THREE.SphereGeometry(0.24, 32, 22);
  if (node.group === 'security') return new THREE.SphereGeometry(0.23, 32, 22);
  return new THREE.SphereGeometry(0.21, 32, 22);
}

function createRadialGlowMaterial(hex: number, opacity: number): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: {
      uColor: { value: new THREE.Color(hex) },
      uOpacity: { value: opacity },
    },
    vertexShader: `
      varying vec3 vNormal;
      varying vec3 vViewDir;
      void main() {
        vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
        vNormal = normalize(normalMatrix * normal);
        vViewDir = normalize(-mvPos.xyz);
        gl_Position = projectionMatrix * mvPos;
      }
    `,
    fragmentShader: `
      uniform vec3 uColor;
      uniform float uOpacity;
      varying vec3 vNormal;
      varying vec3 vViewDir;
      void main() {
        float rim = 1.0 - max(dot(vNormal, vViewDir), 0.0);
        float glow = pow(rim, 2.2) * uOpacity;
        gl_FragColor = vec4(uColor, glow);
      }
    `,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.FrontSide,
  });
}

export const SpatialNeuralCore: React.FC<Props> = ({
  nodes,
  edges,
  pulses,
  selectedNodeId,
  onSelectNode,
}) => {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const labelLayerRef = useRef<HTMLDivElement | null>(null);

  const nodesRef = useRef(nodes);
  const edgesRef = useRef(edges);
  const pulsesRef = useRef(pulses);
  const selectedRef = useRef(selectedNodeId);
  const onSelectRef = useRef(onSelectNode);

  nodesRef.current = nodes;
  edgesRef.current = edges;
  pulsesRef.current = pulses;
  selectedRef.current = selectedNodeId;
  onSelectRef.current = onSelectNode;

  const [hoveredId, setHoveredId] = useState<string | null>(null);
  const hoveredRef = useRef<string | null>(null);
  hoveredRef.current = hoveredId;

  const [webglError, setWebglError] = useState<string | null>(null);
  const orbitRef = useRef({
    theta: 0.16,
    phi: 1.38,
    radius: 7.5,
    panX: 0,
    panY: 0,
    targetTheta: 0.16,
    targetPhi: 1.38,
    targetRadius: 7.5,
    targetPanX: 0,
    targetPanY: 0,
  });

  const selectedNode = useMemo(
    () => nodes.find((n) => n.id === selectedNodeId) || null,
    [nodes, selectedNodeId]
  );

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({
        antialias: true,
        alpha: true,
        powerPreference: 'default',
      });
    } catch (err) {
      setWebglError(err instanceof Error ? err.message : 'WebGL unavailable');
      return;
    }

    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(container.clientWidth, container.clientHeight);
    container.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    scene.fog = new THREE.FogExp2(0x0b0c10, 0.052);
    const camera = new THREE.PerspectiveCamera(
      44,
      Math.max(1, container.clientWidth) / Math.max(1, container.clientHeight),
      0.1,
      100
    );

    scene.add(new THREE.AmbientLight(0xdbeafe, 0.72));
    const keyLight = new THREE.DirectionalLight(0xe0f2fe, 1.45);
    keyLight.position.set(5, 8, 6);
    scene.add(keyLight);
    const rimLight = new THREE.DirectionalLight(0x7dd3fc, 0.75);
    rimLight.position.set(-6, -3, -5);
    scene.add(rimLight);
    const corePointLight = new THREE.PointLight(0xd6a15c, 1.2, 8.5, 1.8);
    corePointLight.position.set(...NODE_POSITIONS_3D.cognitive_core);
    scene.add(corePointLight);

    // Precision polar neural-horizon grid (rings + 12 azimuth spokes)
    const refGroup = new THREE.Group();
    refGroup.position.y = -2.35;
    for (const [idx, r] of [1.8, 3.0, 4.2, 5.4].entries()) {
      const ringGeo = new THREE.RingGeometry(r - 0.007, r + 0.007, 128);
      const ringMat = new THREE.MeshBasicMaterial({
        color: idx % 2 === 0 ? 0x7dd3fc : 0x8b95a5,
        transparent: true,
        opacity: idx === 1 ? 0.085 : 0.045,
        side: THREE.DoubleSide,
        depthWrite: false,
      });
      const ring = new THREE.Mesh(ringGeo, ringMat);
      ring.rotation.x = Math.PI / 2;
      refGroup.add(ring);
    }
    const spokePts: THREE.Vector3[] = [];
    for (let i = 0; i < 12; i++) {
      const a = (i / 12) * Math.PI * 2;
      spokePts.push(new THREE.Vector3(Math.cos(a) * 1.4, 0, Math.sin(a) * 1.4));
      spokePts.push(new THREE.Vector3(Math.cos(a) * 5.4, 0, Math.sin(a) * 5.4));
    }
    const spokeGeo = new THREE.BufferGeometry().setFromPoints(spokePts);
    const spokeMat = new THREE.LineBasicMaterial({ color: 0x7dd3fc, transparent: true, opacity: 0.045 });
    refGroup.add(new THREE.LineSegments(spokeGeo, spokeMat));
    scene.add(refGroup);

    // Deterministic 3D cortical background lattice (secondary synaptic nodes + filaments)
    let seedVal = 42;
    const seeded = () => {
      seedVal = (seedVal * 9301 + 49297) % 233280;
      return seedVal / 233280;
    };
    const bgNodeCount = 64;
    const bgCoords: THREE.Vector3[] = [];
    const bgPositions = new Float32Array(bgNodeCount * 3);
    for (let i = 0; i < bgNodeCount; i++) {
      const theta = seeded() * Math.PI * 2;
      const phi = Math.acos(2 * seeded() - 1);
      const radius = 3.3 + seeded() * 2.7;
      const x = Math.sin(phi) * Math.cos(theta) * radius;
      const y = Math.cos(phi) * radius * 0.68;
      const z = Math.sin(phi) * Math.sin(theta) * radius;
      bgCoords.push(new THREE.Vector3(x, y, z));
      bgPositions[i * 3] = x;
      bgPositions[i * 3 + 1] = y;
      bgPositions[i * 3 + 2] = z;
    }
    const bgNodeGeo = new THREE.BufferGeometry();
    bgNodeGeo.setAttribute('position', new THREE.Float32BufferAttribute(bgPositions, 3));
    const bgNodeMat = new THREE.PointsMaterial({
      color: 0x7dd3fc,
      size: 0.048,
      transparent: true,
      opacity: 0.36,
      depthWrite: false,
      sizeAttenuation: true,
    });
    const bgNodes = new THREE.Points(bgNodeGeo, bgNodeMat);

    const filamentPts: THREE.Vector3[] = [];
    const filamentPairs: [THREE.Vector3, THREE.Vector3][] = [];
    for (let i = 0; i < bgNodeCount; i++) {
      for (let j = i + 1; j < bgNodeCount; j++) {
        const d = bgCoords[i].distanceTo(bgCoords[j]);
        if (d < 2.25) {
          filamentPts.push(bgCoords[i], bgCoords[j]);
          if (filamentPairs.length < 18) filamentPairs.push([bgCoords[i], bgCoords[j]]);
        }
      }
    }
    const filamentGeo = new THREE.BufferGeometry().setFromPoints(filamentPts);
    const filamentMat = new THREE.LineBasicMaterial({
      color: 0x5c728a,
      transparent: true,
      opacity: 0.14,
      depthWrite: false,
    });
    const bgFilaments = new THREE.LineSegments(filamentGeo, filamentMat);

    const corticalGroup = new THREE.Group();
    corticalGroup.add(bgNodes, bgFilaments);

    // Subtle background synaptic sparks drifting along cortical filaments
    const sparkGeo = new THREE.SphereGeometry(0.024, 8, 8);
    const sparkMat = new THREE.MeshBasicMaterial({ color: 0x7dd3fc, transparent: true, opacity: 0.55 });
    const bgSparks: { mesh: THREE.Mesh; a: THREE.Vector3; b: THREE.Vector3; speed: number; phase: number }[] = [];
    for (let i = 0; i < Math.min(12, filamentPairs.length); i++) {
      const sm = new THREE.Mesh(sparkGeo, sparkMat);
      corticalGroup.add(sm);
      bgSparks.push({
        mesh: sm,
        a: filamentPairs[i][0],
        b: filamentPairs[i][1],
        speed: 0.18 + seeded() * 0.22,
        phase: seeded(),
      });
    }
    scene.add(corticalGroup);

    // Fine atmospheric dust motes
    const motePositions = new Float32Array(120 * 3);
    for (let i = 0; i < 120; i++) {
      const theta = seeded() * Math.PI * 2;
      const phi = Math.acos(2 * seeded() - 1);
      const radius = 2.6 + seeded() * 3.4;
      motePositions[i * 3] = Math.sin(phi) * Math.cos(theta) * radius;
      motePositions[i * 3 + 1] = Math.cos(phi) * radius * 0.72;
      motePositions[i * 3 + 2] = Math.sin(phi) * Math.sin(theta) * radius;
    }
    const moteGeometry = new THREE.BufferGeometry();
    moteGeometry.setAttribute('position', new THREE.Float32BufferAttribute(motePositions, 3));
    const moteMaterial = new THREE.PointsMaterial({
      color: 0xd6a15c,
      size: 0.022,
      transparent: true,
      opacity: 0.24,
      depthWrite: false,
      sizeAttenuation: true,
    });
    const ambientMotes = new THREE.Points(moteGeometry, moteMaterial);
    scene.add(ambientMotes);

    // Core gyroscopic orbital rings + geodesic neural shell
    const coreRing1 = new THREE.Mesh(
      new THREE.TorusGeometry(0.74, 0.009, 12, 112),
      new THREE.MeshBasicMaterial({ color: 0xd6a15c, transparent: true, opacity: 0.55 })
    );
    const coreRing2 = new THREE.Mesh(
      new THREE.TorusGeometry(0.94, 0.007, 12, 112),
      new THREE.MeshBasicMaterial({ color: 0x7dd3fc, transparent: true, opacity: 0.34 })
    );
    const coreRing3 = new THREE.Mesh(
      new THREE.TorusGeometry(1.14, 0.005, 12, 112),
      new THREE.MeshBasicMaterial({ color: 0x8b95a5, transparent: true, opacity: 0.22 })
    );
    const coreLattice = new THREE.Mesh(
      new THREE.IcosahedronGeometry(0.56, 2),
      new THREE.MeshBasicMaterial({ color: 0x7dd3fc, wireframe: true, transparent: true, opacity: 0.18 })
    );
    coreRing1.position.set(...NODE_POSITIONS_3D.cognitive_core);
    coreRing2.position.set(...NODE_POSITIONS_3D.cognitive_core);
    coreRing3.position.set(...NODE_POSITIONS_3D.cognitive_core);
    coreLattice.position.set(...NODE_POSITIONS_3D.cognitive_core);
    coreRing2.rotation.x = Math.PI / 3;
    coreRing3.rotation.y = Math.PI / 4;
    scene.add(coreRing1, coreRing2, coreRing3, coreLattice);

    const nodeMeshes = new Map<
      string,
      {
        mesh: THREE.Mesh;
        halo: THREE.Mesh;
        cage: THREE.Mesh;
        mat: THREE.MeshStandardMaterial;
        haloMat: THREE.ShaderMaterial;
        cageMat: THREE.MeshBasicMaterial;
      }
    >();
    const pickables: THREE.Mesh[] = [];

    const ensureNodeMeshes = (list: CognitiveNode[]) => {
      for (const n of list) {
        if (nodeMeshes.has(n.id)) continue;
        const isCore = n.id === 'cognitive_core';
        const pos = NODE_POSITIONS_3D[n.id] || [(n.x - 0.5) * 5.2, (0.5 - n.y) * 4.0, 0];
        const geo = createNodeGeometry(n);
        const statusHex = STATUS_HEX[n.status] || 0x7a889b;
        const mat = new THREE.MeshStandardMaterial({
          color: 0x26313d,
          emissive: statusHex,
          emissiveIntensity: isCore ? 0.72 : 0.42,
          roughness: 0.28,
          metalness: 0.55,
        });
        const mesh = new THREE.Mesh(geo, mat);
        mesh.position.set(pos[0], pos[1], pos[2]);
        mesh.userData = { nodeId: n.id };
        scene.add(mesh);
        pickables.push(mesh);

        const cageGeo = new THREE.IcosahedronGeometry(isCore ? 0.5 : 0.31, 1);
        const cageMat = new THREE.MeshBasicMaterial({
          color: statusHex,
          wireframe: true,
          transparent: true,
          opacity: isCore ? 0.24 : 0.14,
          depthWrite: false,
        });
        const cage = new THREE.Mesh(cageGeo, cageMat);
        cage.position.copy(mesh.position);
        scene.add(cage);

        const haloGeo = new THREE.SphereGeometry(isCore ? 0.72 : 0.38, 24, 24);
        const haloMat = createRadialGlowMaterial(statusHex, isCore ? 0.65 : 0.38);
        const halo = new THREE.Mesh(haloGeo, haloMat);
        halo.position.copy(mesh.position);
        scene.add(halo);

        nodeMeshes.set(n.id, { mesh, halo, cage, mat, haloMat, cageMat });
      }
    };

    const edgeCurves = new Map<
      string,
      { curve: THREE.QuadraticBezierCurve3; tube: THREE.Mesh; mat: THREE.MeshBasicMaterial }
    >();
    const ensureEdges = (list: CognitiveEdge[]) => {
      for (const e of list) {
        if (edgeCurves.has(e.id)) continue;
        const sObj = nodeMeshes.get(e.source);
        const tObj = nodeMeshes.get(e.target);
        if (!sObj || !tObj) continue;
        const p1 = sObj.mesh.position;
        const p2 = tObj.mesh.position;
        const mid = new THREE.Vector3().addVectors(p1, p2).multiplyScalar(0.5);
        const bend = ((e.id.length * 17) % 11) / 11 - 0.5;
        mid.y += 0.26 + bend * 0.42;
        mid.z += (p1.x - p2.x) * 0.09 + bend * 0.22;
        const curve = new THREE.QuadraticBezierCurve3(p1.clone(), mid, p2.clone());
        const tubeGeo = new THREE.TubeGeometry(curve, 36, 0.011, 6, false);
        const mat = new THREE.MeshBasicMaterial({
          color: 0x64788c,
          transparent: true,
          opacity: 0.32,
          depthWrite: false,
        });
        const tube = new THREE.Mesh(tubeGeo, mat);
        scene.add(tube);
        edgeCurves.set(e.id, { curve, tube, mat });
      }
    };

    const pulsePool: { core: THREE.Mesh; halo: THREE.Mesh }[] = [];
    const pulseGeo = new THREE.SphereGeometry(0.052, 12, 12);
    const pulseHaloGeo = new THREE.SphereGeometry(0.11, 12, 12);
    for (let i = 0; i < 24; i++) {
      const core = new THREE.Mesh(
        pulseGeo,
        new THREE.MeshBasicMaterial({ color: 0xfde68a, transparent: true, opacity: 0.96 })
      );
      const halo = new THREE.Mesh(
        pulseHaloGeo,
        new THREE.MeshBasicMaterial({
          color: 0xd6a15c,
          transparent: true,
          opacity: 0.35,
          blending: THREE.AdditiveBlending,
          depthWrite: false,
        })
      );
      core.visible = false;
      halo.visible = false;
      scene.add(core, halo);
      pulsePool.push({ core, halo });
    }

    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    let dragging = false;
    let panMode = false;
    let moved = false;
    let lastX = 0;
    let lastY = 0;

    const onPointerDown = (ev: PointerEvent) => {
      dragging = true;
      panMode = ev.button === 2 || ev.shiftKey;
      moved = false;
      lastX = ev.clientX;
      lastY = ev.clientY;
    };

    const onPointerMove = (ev: PointerEvent) => {
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;

      if (dragging) {
        const dx = ev.clientX - lastX;
        const dy = ev.clientY - lastY;
        if (Math.hypot(dx, dy) > 3) moved = true;
        lastX = ev.clientX;
        lastY = ev.clientY;
        if (panMode) {
          orbitRef.current.targetPanX = Math.max(-2.5, Math.min(2.5, orbitRef.current.targetPanX - dx * 0.006));
          orbitRef.current.targetPanY = Math.max(-2.0, Math.min(2.0, orbitRef.current.targetPanY + dy * 0.006));
        } else {
          orbitRef.current.targetTheta -= dx * 0.0055;
          orbitRef.current.targetPhi = Math.max(0.55, Math.min(2.45, orbitRef.current.targetPhi - dy * 0.0055));
        }
        return;
      }

      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObjects(pickables, false);
      const hitId = hits[0]?.object?.userData?.nodeId || null;
      if (hitId !== hoveredRef.current) setHoveredId(hitId);
    };

    const onPointerUp = (ev: PointerEvent) => {
      const wasMoved = moved;
      dragging = false;
      if (!wasMoved && ev.button === 0) {
        const rect = renderer.domElement.getBoundingClientRect();
        pointer.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
        pointer.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
        raycaster.setFromCamera(pointer, camera);
        const hits = raycaster.intersectObjects(pickables, false);
        const hitId = hits[0]?.object?.userData?.nodeId || null;
        onSelectRef.current(hitId === selectedRef.current ? null : hitId);
      }
    };

    const onWheel = (ev: WheelEvent) => {
      ev.preventDefault();
      orbitRef.current.targetRadius = Math.max(3.8, Math.min(10.5, orbitRef.current.targetRadius + ev.deltaY * 0.004));
    };

    const onContextMenu = (ev: MouseEvent) => ev.preventDefault();

    const dom = renderer.domElement;
    dom.addEventListener('pointerdown', onPointerDown);
    dom.addEventListener('contextmenu', onContextMenu);
    window.addEventListener('pointermove', onPointerMove);
    window.addEventListener('pointerup', onPointerUp);
    dom.addEventListener('wheel', onWheel, { passive: false });

    const resizeObserver = new ResizeObserver(() => {
      if (!container) return;
      const w = Math.max(300, container.clientWidth);
      const h = Math.max(240, container.clientHeight);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    });
    resizeObserver.observe(container);

    let raf = 0;
    const projVec = new THREE.Vector3();

    const animate = (nowMs: number) => {
      const t = nowMs * 0.001;
      const curNodes = nodesRef.current;
      const curEdges = edgesRef.current;
      ambientMotes.rotation.y = t * 0.014;
      ambientMotes.rotation.x = Math.sin(t * 0.08) * 0.035;
      corticalGroup.rotation.y = -t * 0.012;
      for (const sp of bgSparks) {
        const frac = (t * sp.speed + sp.phase) % 1;
        sp.mesh.position.lerpVectors(sp.a, sp.b, frac);
      }
      ensureNodeMeshes(curNodes);
      ensureEdges(curEdges);

      const o = orbitRef.current;
      o.theta += (o.targetTheta - o.theta) * 0.1;
      o.phi += (o.targetPhi - o.phi) * 0.1;
      o.radius += (o.targetRadius - o.radius) * 0.12;
      o.panX += (o.targetPanX - o.panX) * 0.12;
      o.panY += (o.targetPanY - o.panY) * 0.12;
      if (!dragging) o.targetTheta += 0.00045;

      camera.position.set(
        o.panX + o.radius * Math.sin(o.phi) * Math.sin(o.theta),
        o.panY + o.radius * Math.cos(o.phi),
        o.radius * Math.sin(o.phi) * Math.cos(o.theta)
      );
      camera.lookAt(o.panX, o.panY, 0);

      const coreNode = curNodes.find((n) => n.id === 'cognitive_core');
      const coreBusy = coreNode?.status === 'processing';
      coreRing1.rotation.z = t * (coreBusy ? 0.65 : 0.18);
      coreRing1.rotation.x = 0.45 + Math.sin(t * 0.3) * 0.08;
      coreRing2.rotation.y = -t * (coreBusy ? 0.5 : 0.14);
      coreRing3.rotation.z = -t * (coreBusy ? 0.38 : 0.1);
      coreRing3.rotation.x = Math.PI / 5 + Math.cos(t * 0.22) * 0.06;
      coreLattice.rotation.y = -t * (coreBusy ? 0.28 : 0.09);
      coreLattice.rotation.x = t * 0.05;
      corePointLight.intensity = coreBusy ? 1.85 + 0.35 * Math.sin(t * 4.5) : 1.15;

      const w = container.clientWidth;
      const h = container.clientHeight;
      const selId = selectedRef.current;
      const hovId = hoveredRef.current;

      const labelContainer = labelLayerRef.current;
      for (const n of curNodes) {
        const entry = nodeMeshes.get(n.id);
        if (!entry) continue;
        const colorHex = STATUS_HEX[n.status] || 0x7a889b;
        const isSel = selId === n.id;
        const isHov = hovId === n.id;
        const isProc = n.status === 'processing';

        entry.mat.emissive.setHex(colorHex);
        entry.mat.emissiveIntensity = isProc ? 0.85 + 0.25 * Math.sin(t * 4.5) : isSel || isHov ? 0.72 : 0.42;
        entry.haloMat.uniforms.uColor.value.setHex(colorHex);
        entry.haloMat.uniforms.uOpacity.value = isProc
          ? 0.72 + 0.2 * Math.sin(t * 4.5)
          : isSel || isHov
            ? 0.68
            : n.id === 'cognitive_core'
              ? 0.52
              : 0.32;
        entry.cageMat.color.setHex(colorHex);
        entry.cageMat.opacity = isProc ? 0.42 : isSel || isHov ? 0.36 : 0.14;
        const scale = isProc ? 1 + 0.08 * Math.sin(t * 4.5) : isSel || isHov ? 1.16 : 1.0;
        entry.mesh.scale.setScalar(scale);
        entry.cage.scale.setScalar(scale);
        entry.cage.rotation.y = t * 0.12;
        if (n.id === 'cognitive_core') {
          entry.mesh.rotation.y = t * 0.22;
        }

        if (labelContainer) {
          const el = labelContainer.querySelector<HTMLElement>(`[data-node-label="${n.id}"]`);
          if (el) {
            projVec.copy(entry.mesh.position).project(camera);
            if (projVec.z > 1) {
              el.style.opacity = '0';
            } else {
              const rawSx = (projVec.x * 0.5 + 0.5) * w;
              const rawSy = (-projVec.y * 0.5 + 0.5) * h;
              const sx = Math.max(76, Math.min(w - 76, rawSx));
              const sy = Math.max(16, Math.min(h - 58, rawSy));
              el.style.opacity = isSel || isHov || n.status !== 'idle' || n.id === 'cognitive_core' ? '1' : '0.84';
              el.style.transform = `translate3d(${sx.toFixed(1)}px, ${(sy + (n.id === 'cognitive_core' ? 40 : 28)).toFixed(1)}px, 0) translate(-50%, 0)`;
            }
          }
        }
      }

      const nowSec = Date.now() / 1000;
      const activePulses = pulsesRef.current.filter((p) => nowSec - p.timestamp < 3.5);
      for (const e of curEdges) {
        const ec = edgeCurves.get(e.id);
        if (!ec) continue;
        const hasPulse = activePulses.some((p) => p.edge_id === e.id);
        const linked = selId === e.source || selId === e.target || hovId === e.source || hovId === e.target;
        ec.mat.color.setHex(hasPulse ? 0xd6a15c : linked ? 0x7dd3fc : 0x5c728a);
        ec.mat.opacity = hasPulse ? 0.82 : linked ? 0.58 : 0.26;
      }

      pulsePool.forEach(({ core, halo }) => {
        core.visible = false;
        halo.visible = false;
      });
      activePulses.slice(0, pulsePool.length).forEach((p, idx) => {
        const ec = edgeCurves.get(p.edge_id);
        if (!ec) return;
        const { core, halo } = pulsePool[idx];
        const frac = ((nowSec - p.timestamp) * 0.8) % 1;
        ec.curve.getPoint(frac, core.position);
        halo.position.copy(core.position);
        const pulseHex = p.status === 'error' ? 0xdf7772 : 0xfbbf24;
        (core.material as THREE.MeshBasicMaterial).color.setHex(p.status === 'error' ? 0xfca5a5 : 0xfef08a);
        (halo.material as THREE.MeshBasicMaterial).color.setHex(pulseHex);
        core.visible = true;
        halo.visible = true;
      });

      renderer.render(scene, camera);
      raf = requestAnimationFrame(animate);
    };

    raf = requestAnimationFrame(animate);

    return () => {
      cancelAnimationFrame(raf);
      resizeObserver.disconnect();
      dom.removeEventListener('pointerdown', onPointerDown);
      dom.removeEventListener('contextmenu', onContextMenu);
      window.removeEventListener('pointermove', onPointerMove);
      window.removeEventListener('pointerup', onPointerUp);
      dom.removeEventListener('wheel', onWheel);
      moteGeometry.dispose();
      moteMaterial.dispose();
      bgNodeGeo.dispose();
      bgNodeMat.dispose();
      filamentGeo.dispose();
      filamentMat.dispose();
      sparkGeo.dispose();
      sparkMat.dispose();
      spokeGeo.dispose();
      spokeMat.dispose();
      pulseGeo.dispose();
      pulseHaloGeo.dispose();
      renderer.dispose();
      if (dom.parentNode === container) container.removeChild(dom);
    };
  }, []);

  return (
    <div className="spatial-core-wrap">
      {webglError ? (
        <div className="empty-state">3D Spatial Core unavailable: {webglError}</div>
      ) : (
        <div
          ref={mountRef}
          className="spatial-canvas-mount"
          style={{ cursor: hoveredId ? 'pointer' : 'grab' }}
        />
      )}

      <div ref={labelLayerRef} className="spatial-label-layer" aria-hidden="true">
        {nodes.map((n) => (
          <div
            key={n.id}
            data-node-label={n.id}
            className={`spatial-node-tag ${selectedNodeId === n.id ? 'selected' : ''} st-${n.status}`}
          >
            <span className={`tag-dot st-${n.status}`} />
            <span className="tag-name">{n.label}</span>
          </div>
        ))}
      </div>

      <div className="spatial-camera-controls">
        <button type="button" title="Zoom In" onClick={() => { orbitRef.current.targetRadius = Math.max(3.8, orbitRef.current.targetRadius - 0.8); }}>
          <ZoomIn size={14} />
        </button>
        <button type="button" title="Zoom Out" onClick={() => { orbitRef.current.targetRadius = Math.min(10.5, orbitRef.current.targetRadius + 0.8); }}>
          <ZoomOut size={14} />
        </button>
        <button
          type="button"
          title="Reset Camera"
          onClick={() => {
            orbitRef.current.targetTheta = 0.16;
            orbitRef.current.targetPhi = 1.38;
            orbitRef.current.targetRadius = 7.5;
            orbitRef.current.targetPanX = 0;
            orbitRef.current.targetPanY = 0;
          }}
        >
          <RotateCcw size={14} />
        </button>
      </div>

      {selectedNode && (
        <aside className="floating-inspector" aria-label="Subsystem Inspector">
          <div className="fi-header">
            <div>
              <span className="fi-kicker">{selectedNode.role}</span>
              <h3>{selectedNode.label}</h3>
            </div>
            <button type="button" className="icon-ghost" onClick={() => onSelectNode(null)} aria-label="Close inspector">
              <X size={16} />
            </button>
          </div>

          <div className="fi-status-line">
            <span className={`os-badge st-${selectedNode.status}`}>{selectedNode.status}</span>
            <span className="mono-meta">{selectedNode.event_count} events · {selectedNode.avg_latency_ms} ms</span>
          </div>

          <p className="fi-purpose">{selectedNode.purpose}</p>

          <div className="fi-section">
            <label>Current Operation</label>
            <div className="fi-surface">{selectedNode.current_task}</div>
          </div>

          <div className="fi-cols">
            <div className="fi-section">
              <label>Inputs</label>
              <ul className="fi-list">{selectedNode.inputs.map((i) => <li key={i}>{i}</li>)}</ul>
            </div>
            <div className="fi-section">
              <label>Outputs</label>
              <ul className="fi-list">{selectedNode.outputs.map((o) => <li key={o}>{o}</li>)}</ul>
            </div>
          </div>

          <div className="fi-section">
            <label>Pathways</label>
            <div className="fi-chips">
              {selectedNode.connected_to.map((cid) => (
                <button key={cid} type="button" className="fi-chip" onClick={() => onSelectNode(cid)}>
                  {nodes.find((n) => n.id === cid)?.label || cid}
                </button>
              ))}
            </div>
          </div>

          {selectedNode.error_count > 0 && (
            <div className="fi-error">
              <AlertTriangle size={14} />
              <span>{selectedNode.error_count} error(s): {selectedNode.last_error || 'Check logs'}</span>
            </div>
          )}

          <div className="fi-section">
            <label>Recent Telemetry</label>
            <div className="fi-log">
              {selectedNode.recent_activity.length === 0 ? (
                <span className="mono-meta">No recent module activity recorded.</span>
              ) : (
                selectedNode.recent_activity.map((line, i) => <div key={i}>{line}</div>)
              )}
            </div>
          </div>
        </aside>
      )}
    </div>
  );
};
