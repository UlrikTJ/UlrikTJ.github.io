// Fiber presets describe the fiber only, not the waveguide.
const FIBERS = {
    UHNA3: { glassSizeSlider: 1.8, glassIndexSlider: 1.4949, glassCladdingSlider: 1.4533, wavelengthSlider: 800 },
    '780HP': { glassSizeSlider: 4.4, glassIndexSlider: 1.4571, glassCladdingSlider: 1.4517, wavelengthSlider: 900 }
};

const element = id => document.getElementById(id);
const slider = id => parseFloat(element(id).value);

function updateLabel(labelId, value) {
    element(labelId).textContent = value;
}

function updateStructureTypeFields() {
    const structure = element('structureTypeSelect').value;
    element('taperAngleSlider').parentNode.style.display = structure === 'taper' ? 'block' : 'none';
    const coating = structure === 'ar_coating' ? 'block' : 'none';
    element('arCoatingThicknessRow').style.display = coating;
    element('arCoatingIndexRow').style.display = coating;
}

function updateFiberTypeFields() {
    const preset = FIBERS[element('fiberTypeSelect').value];
    for (const id of Object.keys(FIBERS.UHNA3)) {
        element(id).disabled = Boolean(preset);
        if (preset) {
            element(id).value = preset[id];
            updateLabel(id.replace('Slider', 'Label'), preset[id]);
        }
    }
}

function efficiencyColor(efficiency) {
    if (efficiency > 80) return 'rgba(46, 204, 113, 0.15)';
    if (efficiency > 50) return 'rgba(52, 152, 219, 0.15)';
    if (efficiency > 30) return 'rgba(241, 196, 15, 0.15)';
    return 'rgba(231, 76, 60, 0.15)';
}

function showResult({ efficiency, heatmap }) {
    element('resultsContainer').innerHTML = `
        <h3 class="mb-3">Simulation Results</h3>
        <div class="result-item" style="background: ${efficiencyColor(efficiency)}">
            <strong>${efficiency.toFixed(1)}%</strong>
            <span>Coupling Efficiency</span>
        </div>
        <div class="visualization-container mt-4">
            <div class="viz-title">
                <span><i class="bi bi-hdd-stack"></i> Electric Field Distribution</span>
            </div>
            <div class="viz-content">
                <img id="simulationImage" src="${heatmap}" alt="Electric field distribution">
            </div>
        </div>`;
}

function showError(message) {
    element('resultsContainer').innerHTML = `
        <div class="alert alert-danger mb-0" role="alert">
            <h4 class="alert-heading">The simulation didn't run</h4>
            <p class="mb-0"></p>
        </div>`;
    element('resultsContainer').querySelector('p').textContent = message;
}

async function runSimulation() {
    const button = element('runButton');
    button.disabled = true;
    element('resultsContainer').innerHTML = '<div class="loading"><div class="loading-spinner"></div></div>';
    try {
        // Lengths are sent in metres.
        showResult(await callApi('/simulate', {
            structure: element('structureTypeSelect').value,
            outerRadius: slider('radiusSlider') * 1e-6,
            innerRadius: slider('innerRadiusSlider') * 1e-9,
            n1: slider('n1Slider'),
            n2: slider('n2Slider'),
            modes: slider('modesSlider'),
            wavelength: slider('wavelengthSlider') * 1e-9,
            glassIndex: slider('glassIndexSlider'),
            glassCladdingIndex: slider('glassCladdingSlider'),
            glassSize: slider('glassSizeSlider') / 2 * 1e-6, // the API takes the core's radius
            glassDistance: slider('glassDistanceSlider') * 1e-9,
            taperAngle: slider('taperAngleSlider'),
            arIndex: slider('arIndexSlider'),
            arThickness: slider('arThicknessSlider') * 1e-9
        }));
    } catch (error) {
        showError(error.message);
    } finally {
        button.disabled = false;
    }
}

updateStructureTypeFields();
updateFiberTypeFields();
