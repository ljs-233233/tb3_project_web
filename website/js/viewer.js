// 3D viewer for glTF models (the TurtleBot3 Burger, the terrain course).
// Bundled by website/build.py (esbuild) into docs/assets/js/viewer.min.js.
// Usage in HTML:
//   <div class="viewer" data-model="assets/model/burger.glb" data-label="3D model of ...">
//     <p class="viewer-status">Loading 3D model…</p></div>
// Options: data-floor="none" (no floor disc/grid, e.g. for a terrain model),
//          data-view="top" (start looking down from higher up).
// The camera frames the model automatically. The model loads only when the viewer scrolls
// into view (or is clicked). It turns slowly until the visitor drags it or moves the keyboard
// focus to it (and never for visitors who ask for reduced motion).
import {
  ACESFilmicToneMapping, AmbientLight, Box3, CircleGeometry, Color, DirectionalLight,
  HemisphereLight, Mesh, MeshStandardMaterial, PerspectiveCamera, Scene, SRGBColorSpace,
  Vector3, WebGLRenderer, GridHelper,
} from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';

function start(el) {
  if (el.dataset.started) return;
  el.dataset.started = '1';
  const status = el.querySelector('.viewer-status');
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;

  let renderer;
  try {
    renderer = new WebGLRenderer({ antialias: true, alpha: true });
  } catch (e) {
    if (status) status.textContent = 'This browser cannot show 3D (WebGL is off).';
    return;
  }
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.outputColorSpace = SRGBColorSpace;
  renderer.toneMapping = ACESFilmicToneMapping;
  renderer.domElement.setAttribute('aria-label', (el.dataset.label || '3D model') + (reduce ? '' : ' (turning; focus or drag it to stop)'));
  renderer.domElement.setAttribute('role', 'img');
  renderer.domElement.tabIndex = 0;   // so keyboard users can reach it, and stop the turning
  el.prepend(renderer.domElement);

  const scene = new Scene();
  const camera = new PerspectiveCamera(32, 1, 0.01, 20);
  camera.position.set(0.42, 0.30, 0.48);
  const withFloor = el.dataset.floor !== 'none';

  scene.add(new HemisphereLight(0xffffff, 0x8a8f99, 1.6));
  scene.add(new AmbientLight(0xffffff, 0.35));
  const key = new DirectionalLight(0xffffff, 2.4);
  key.position.set(0.6, 1.2, 0.8);
  scene.add(key);
  const rim = new DirectionalLight(0xc9d6ff, 1.2);
  rim.position.set(-0.8, 0.6, -0.6);
  scene.add(rim);

  // floor: a soft disc with a 5 cm grid, like the lab floor tape (sized to the model once it loads)
  let disc = null, grid = null;
  if (withFloor) {
    disc = new Mesh(new CircleGeometry(0.32, 64),
      new MeshStandardMaterial({ color: new Color('#e6e3dc'), roughness: 0.95 }));
    disc.rotation.x = -Math.PI / 2;
    scene.add(disc);
    grid = new GridHelper(0.6, 12, 0xc4c1b9, 0xd6d3cb);
    grid.position.y = 0.0005;
    scene.add(grid);
  }

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.autoRotate = !reduce;
  controls.autoRotateSpeed = 1.2;
  controls.maxPolarAngle = Math.PI * 0.49;

  const size = () => {
    const w = el.clientWidth, h = el.clientHeight;
    renderer.setSize(w, h, false);
    camera.aspect = w / Math.max(h, 1);
    camera.updateProjectionMatrix();
  };
  const ro = new ResizeObserver(size);
  ro.observe(el);
  size();

  new GLTFLoader().load(el.dataset.model, (gltf) => {
    const model = gltf.scene;
    scene.add(model);
    const box = new Box3().setFromObject(model);
    const c = box.getCenter(new Vector3());
    const r = Math.max(box.getSize(new Vector3()).length() / 2, 1e-3);   // bounding-sphere radius
    const dist = 1.15 * r / Math.sin((camera.fov * Math.PI / 180) / 2);
    const dir = el.dataset.view === 'top' ? new Vector3(0.35, 0.9, 0.45) : new Vector3(0.42, 0.30, 0.48);
    camera.position.copy(c).add(dir.normalize().multiplyScalar(dist));
    camera.near = dist / 100;
    camera.far = dist * 20;
    camera.updateProjectionMatrix();
    controls.minDistance = dist * 0.3;
    controls.maxDistance = dist * 2.5;
    if (disc && r > 0.3) {            // big model: grow the floor with it
      const k = r / 0.165;
      disc.scale.setScalar(k);
      grid.scale.setScalar(k);
    }
    controls.target.set(c.x, c.y * 0.9, c.z);
    controls.update();
    if (status) status.remove();
  }, (ev) => {
    if (status && ev.total) status.textContent = `Loading 3D model… ${Math.round(100 * ev.loaded / ev.total)}%`;
  }, () => {
    if (status) status.textContent = 'Could not load the 3D model.';
  });

  // stop auto-rotate once the visitor takes over (a drag, or the keyboard focus)
  const stopTurning = () => { controls.autoRotate = false; };
  renderer.domElement.addEventListener('pointerdown', stopTurning);
  renderer.domElement.addEventListener('focus', stopTurning);

  let visible = true;
  new IntersectionObserver((entries) => { visible = entries[0].isIntersecting; }).observe(el);
  renderer.setAnimationLoop(() => {
    if (!visible) return;
    controls.update();
    renderer.render(scene, camera);
  });
}

for (const el of document.querySelectorAll('.viewer[data-model]')) {
  const io = new IntersectionObserver((entries, obs) => {
    if (entries.some((e) => e.isIntersecting)) { obs.disconnect(); start(el); }
  }, { rootMargin: '200px' });
  io.observe(el);
  el.addEventListener('click', () => start(el), { once: true });
}
