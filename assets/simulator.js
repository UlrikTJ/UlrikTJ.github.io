// Each control: [name in the API, label, unit, lowest, highest, step, start, metres (or other
// API units) per slider unit, the only structure it applies to].
const MAIN = [
    ['innerRadius', 'Waveguide radius', 'nm', 100, 3000, 50, 1000, 1e-9],
    ['arThickness', 'Coating thickness', 'nm', 10, 500, 1, 87, 1e-9, 'ar_coating'],
    ['arIndex', 'Coating refractive index', '', 1, 3.5, 0.05, 2.3, 1, 'ar_coating'],
    ['taperAngle', 'Tip angle', '°', 1, 90, 1, 20, 1, 'taper'],
    ['glassDistance', 'Gap to the fiber', 'nm', 1, 1000, 1, 1, 1e-9],
    ['wavelength', 'Wavelength', 'nm', 800, 1600, 10, 800, 1e-9]
];
const MORE = [
    ['glassSize', 'Fiber core diameter', 'μm', 0.5, 10, 0.1, 1.8, 0.5e-6], // the API takes the radius
    ['glassIndex', 'Fiber core index', '', 1, 2, 0.0001, 1.4949, 1],
    ['glassCladdingIndex', 'Fiber cladding index', '', 1, 2, 0.0001, 1.4533, 1],
    ['n1', 'Waveguide index', '', 1, 5, 0.01, 3.5, 1],
    ['n2', 'Index around the waveguide', '', 1, 2, 0.01, 1, 1],
    ['outerRadius', 'Simulated radius', 'μm', 1, 20, 1, 10, 1e-6],
    ['modes', 'Number of modes', '', 10, 150, 10, 100, 1]
];
const CONTROLS = [...MAIN, ...MORE];

const FIBERS = {
    UHNA3: { glassSize: 1.8, glassIndex: 1.4949, glassCladdingIndex: 1.4533, wavelength: 800 },
    '780HP': { glassSize: 4.4, glassIndex: 1.4571, glassCladdingIndex: 1.4517, wavelength: 900 }
};
const EXAMPLES = {
    flat: { structure: 'flat' },
    coating: { structure: 'ar_coating', arIndex: 2.3, arThickness: 87 },
    taper: { structure: 'taper', taperAngle: 20 }
};
const EXAMPLE_BASE = { fiber: 'UHNA3', innerRadius: 1000, glassDistance: 1, n1: 3.5, n2: 1, outerRadius: 10, modes: 100 };

const element = id => document.getElementById(id);
const form = element('controls');
const result = document.querySelector('.result');

const sliderHtml = ([name, label, unit, min, max, step, start]) => `
    <label data-name="${name}">${label} <output></output>
        <input type="range" name="${name}" min="${min}" max="${max}" step="${step}" value="${start}" data-unit="${unit}">
    </label>`;
form.innerHTML = `
    <label>End of the waveguide
        <select name="structure">
            <option value="flat">Flat</option>
            <option value="ar_coating" selected>Flat with a coating</option>
            <option value="taper">Sharpened to a tip</option>
        </select>
    </label>
    <label>Fiber
        <select name="fiber">
            <option>UHNA3</option>
            <option>780HP</option>
            <option value="custom">Custom</option>
        </select>
    </label>
    ${MAIN.map(sliderHtml).join('')}
    <details><summary>More settings</summary>${MORE.map(sliderHtml).join('')}</details>`;

function set(values) {
    for (const [name, value] of Object.entries(values)) form.elements[name].value = value;
}

function updateForm() {
    for (const [name, , unit, , , , , , only] of CONTROLS) {
        const label = form.querySelector(`[data-name="${name}"]`);
        const gap = unit && unit !== '°' ? ' ' : '';
        label.querySelector('output').textContent = form.elements[name].value + gap + unit;
        label.hidden = Boolean(only) && only !== form.elements.structure.value;
    }
}

function request() {
    const body = { structure: form.elements.structure.value };
    for (const [name, , , , , , , scale] of CONTROLS) body[name] = parseFloat(form.elements[name].value) * scale;
    return body;
}

// One simulation at a time. Changes made while one runs are picked up when it's done.
let running = false;
let changed = false;
async function simulate() {
    changed = true;
    if (running) return;
    running = true;
    result.classList.add('busy');
    while (changed) {
        changed = false;
        try {
            const { efficiency, heatmap } = await callApi('/simulate', request());
            element('efficiency').textContent = `${efficiency.toFixed(1)}%`;
            element('status').textContent = 'of the light gets into the fiber';
            element('field').src = heatmap;
            element('field').hidden = false;
        } catch (error) {
            element('efficiency').textContent = '–';
            element('status').textContent = error.message;
        }
    }
    result.classList.remove('busy');
    running = false;
}

let timer;
form.addEventListener('input', ({ target }) => {
    if (target.name === 'fiber') set(FIBERS[target.value] ?? {});
    else if (target.name.startsWith('glass') && target.name !== 'glassDistance') set({ fiber: 'custom' });
    updateForm();
    clearTimeout(timer);
    timer = setTimeout(simulate, 150);
});
form.addEventListener('submit', event => event.preventDefault());

document.querySelectorAll('[data-example]').forEach(button => button.addEventListener('click', () => {
    set({ ...EXAMPLE_BASE, ...FIBERS.UHNA3, ...EXAMPLES[button.dataset.example] });
    updateForm();
    simulate();
    result.scrollIntoView({ block: 'start' });
}));

updateForm();
simulate();
