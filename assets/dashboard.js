const REFRESH_MS = 60000;
const STALE_MS = 5 * 60000;

const TIME_UNITS = {
    '10min': 'minute', hour: 'minute', day: 'hour',
    week: 'day', month: 'day', '6month': 'month', year: 'month'
};

// Each dataset is [label, column in the API's history, colour].
const CHARTS = {
    cpu: { canvas: 'cpuGraph', datasets: [['CPU Usage (%)', 'cpu_usage', '#3498db']] },
    memory: {
        canvas: 'memoryGraph',
        datasets: [
            ['Memory Usage (%)', 'memory_usage', '#9b59b6'],
            ['Disk Usage (%)', 'disk_usage', '#f1c40f']
        ]
    },
    temp: {
        canvas: 'temperatureGraph',
        datasets: [
            ['CPU Temperature (°C)', 'cpu_temp', '#e74c3c'],
            ['GPU Temperature (°C)', 'gpu_temp', '#3498db'],
            ['NVMe Temperature (°C)', 'nvme_temp', '#f39c12']
        ]
    }
};

const charts = {};
const timeRanges = { cpu: 'day', memory: 'day', temp: 'day' };

function createChart({ canvas, datasets }) {
    return new Chart(document.getElementById(canvas), {
        type: 'line',
        data: {
            datasets: datasets.map(([label, , color]) => ({
                label,
                borderColor: color,
                backgroundColor: color + '33',
                borderWidth: 2,
                fill: true,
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
                    grid: { color: 'rgba(0, 0, 0, 0.05)' }
                },
                y: { min: 0, max: 100, grid: { color: 'rgba(0, 0, 0, 0.05)' } }
            },
            plugins: { legend: { labels: { boxWidth: 12, usePointStyle: true } } },
            elements: { point: { radius: 0, hoverRadius: 5 }, line: { tension: 0.2 } }
        }
    });
}

function drawChart(type, range, history) {
    const chart = charts[type];
    chart.options.scales.x.time.unit = TIME_UNITS[range];
    CHARTS[type].datasets.forEach(([, column], i) => {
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
        document.getElementById(id).textContent = value == null ? 'N/A' : value.toFixed(1) + unit;
    };
    show('cpu-usage', latest?.cpu_usage, '%');
    show('memory-usage', latest?.memory_usage, '%');
    show('disk-usage', latest?.disk_usage, '%');
    show('cpu-temp', latest?.cpu_temp, '°C');
    show('gpu-temp', latest?.gpu_temp, '°C');
    show('nvme-temp', latest?.nvme_temp, '°C');
    show('gpu-usage', latest?.gpu_usage?.[0]?.usage, '%');

    document.getElementById('uptime').textContent =
        latest ? formatUptime(Date.now() / 1000 - latest.uptime) : 'N/A';
    document.getElementById('core-usage').innerHTML = '<div class="core-usage-grid">' +
        (latest?.cpu_usage_per_core ?? []).map((usage, i) => `
            <div class="core-item">
                <div class="core-label">Core ${i}</div>
                <div class="core-value">${usage.toFixed(1)}%</div>
            </div>`).join('') + '</div>';

    const readAt = latest && new Date(latest.timestamp);
    const stale = readAt && Date.now() - readAt > STALE_MS;
    showStatus(!latest ? 'No readings yet.' :
        stale ? `No new readings since ${readAt.toLocaleString()}.` : '');
}

function showStatus(message) {
    document.getElementById('status-message').textContent = message;
}

// Load the given charts, asking the API only once per time range.
async function refresh(types) {
    const ranges = [...new Set(types.map(type => timeRanges[type]))];
    try {
        await Promise.all(ranges.map(async range => {
            const { latest, history } = await callApi(`/data.json?range=${range}`);
            showLatest(latest);
            // Skip charts whose range was changed while this was loading.
            types.filter(type => timeRanges[type] === range)
                .forEach(type => drawChart(type, range, history));
        }));
    } catch (error) {
        showStatus(error.message);
    }
}

function markActiveRange(type) {
    document.querySelectorAll(`#${type}-range-selector button`).forEach(button => {
        button.classList.toggle('active',
            button.getAttribute('onclick') === `setTimeRange('${timeRanges[type]}', '${type}')`);
    });
}

function setTimeRange(range, type) {
    timeRanges[type] = range;
    markActiveRange(type);
    refresh([type]);
}

function toggleCores() {
    const cores = document.getElementById('core-usage');
    const hidden = cores.style.display === 'none';
    cores.style.display = hidden ? 'block' : 'none';
    document.getElementById('toggle-text').textContent = hidden ? 'Hide Cores' : 'Show Cores';
}

const chartTypes = Object.keys(CHARTS);
chartTypes.forEach(type => {
    charts[type] = createChart(CHARTS[type]);
    markActiveRange(type);
});
refresh(chartTypes);
setInterval(() => refresh(chartTypes), REFRESH_MS);
