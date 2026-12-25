const REFRESH_MS = 60000;
const STALE_MS = 5 * 60000;

const TIME_UNITS = {
    '10min': 'minute', hour: 'minute', day: 'hour',
    week: 'day', month: 'day', '6month': 'month', year: 'month'
};

// Each dataset is [label, column in the API's history, colour].
const [BLUE, ORANGE, PURPLE] = ['#1f7ad1', '#d9680f', '#7a52c7'];
const CHARTS = {
    cpuGraph: [['CPU', 'cpu_usage', BLUE]],
    memoryGraph: [['Memory', 'memory_usage', BLUE], ['Disk', 'disk_usage', ORANGE]],
    temperatureGraph: [
        ['CPU', 'cpu_temp', BLUE],
        ['Graphics card', 'gpu_temp', ORANGE],
        ['SSD', 'nvme_temp', PURPLE]
    ]
};

const charts = {};
let range = 'day';

Chart.defaults.font.family = getComputedStyle(document.body).fontFamily;
Chart.defaults.font.size = 13;
Chart.defaults.color = '#526078';

function createChart(canvas, datasets) {
    return new Chart(document.getElementById(canvas), {
        type: 'line',
        data: {
            datasets: datasets.map(([label, , color]) => ({
                label,
                borderColor: color,
                backgroundColor: color,
                borderWidth: 2,
                data: []
            }))
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            animation: false,
            interaction: { mode: 'index', intersect: false },
            scales: {
                x: {
                    type: 'time',
                    time: {
                        displayFormats: { minute: 'HH:mm', hour: 'HH:mm', day: 'MMM d', month: 'MMM yyyy' },
                        tooltipFormat: 'd MMM yyyy HH:mm:ss'
                    },
                    adapters: { date: { zone: 'Europe/Copenhagen' } },
                    grid: { color: '#e8ecf2' }
                },
                y: { min: 0, max: 100, grid: { color: '#e8ecf2' } }
            },
            plugins: { legend: { display: datasets.length > 1, align: 'start', labels: { boxWidth: 8, boxHeight: 8, usePointStyle: true } } },
            elements: { point: { radius: 0, hoverRadius: 5 }, line: { tension: 0.2 } }
        }
    });
}

function drawChart(canvas, history) {
    const chart = charts[canvas];
    chart.options.scales.x.time.unit = TIME_UNITS[range];
    CHARTS[canvas].forEach(([, column], i) => {
        chart.data.datasets[i].data = history.map(p => ({ x: p.timestamp, y: p[column] }));
    });
    chart.update();
}

function formatUptime(seconds) {
    const days = Math.floor(seconds / 86400);
    const hours = Math.floor((seconds % 86400) / 3600);
    const minutes = Math.floor((seconds % 3600) / 60);
    return `${days ? `${days}d ` : ''}${days || hours ? `${hours}h ` : ''}${minutes}m`;
}

function showLatest(latest) {
    const show = (id, value, unit) => {
        document.getElementById(id).textContent = value == null ? '–' : Math.round(value) + unit;
    };
    show('cpu-usage', latest?.cpu_usage, '%');
    show('memory-usage', latest?.memory_usage, '%');
    show('disk-usage', latest?.disk_usage, '%');
    show('cpu-temp', latest?.cpu_temp, ' °C');
    show('gpu-temp', latest?.gpu_temp, ' °C');
    show('nvme-temp', latest?.nvme_temp, ' °C');
    show('gpu-usage', latest?.gpu_usage?.[0]?.usage, '%');

    document.getElementById('uptime').textContent =
        latest ? formatUptime(Date.now() / 1000 - latest.uptime) : '–';
    document.getElementById('core-usage').innerHTML = (latest?.cpu_usage_per_core ?? []).map((usage, i) => `
        <label>Core ${i + 1}: ${Math.round(usage)}% <progress max="100" value="${usage}"></progress></label>`).join('');

    const readAt = latest && new Date(latest.timestamp);
    const stale = readAt && Date.now() - readAt > STALE_MS;
    showStatus(!latest ? 'No readings yet.' :
        stale ? `No new readings since ${readAt.toLocaleString()}.` : '');
}

function showStatus(message) {
    document.getElementById('status-message').textContent = message;
}

async function refresh() {
    const requested = range;
    try {
        const { latest, history } = await callApi(`/data.json?range=${requested}`);
        if (requested !== range) return; // another range was picked while this was loading
        showLatest(latest);
        Object.keys(CHARTS).forEach(canvas => drawChart(canvas, history));
    } catch (error) {
        showStatus(error.message);
    }
}

const rangeButtons = document.querySelectorAll('[data-range]');
function setRange(newRange) {
    range = newRange;
    rangeButtons.forEach(button => button.setAttribute('aria-pressed', button.dataset.range === range));
    refresh();
}

for (const [canvas, datasets] of Object.entries(CHARTS)) charts[canvas] = createChart(canvas, datasets);
rangeButtons.forEach(button => button.addEventListener('click', () => setRange(button.dataset.range)));
setRange(range);
setInterval(refresh, REFRESH_MS);
