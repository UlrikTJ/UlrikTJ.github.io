// Show whether the server is up, using its latest reading.
(async () => {
    const live = document.getElementById('live');
    try {
        const { latest } = await callApi('/data.json');
        const ageMinutes = (Date.now() - new Date(latest.timestamp)) / 60000;
        if (ageMinutes > 10) throw new Error('No recent readings');
        const days = Math.floor((Date.now() / 1000 - latest.uptime) / 86400);
        live.textContent = `Running now: CPU at ${Math.round(latest.cpu_usage)}%, `
            + (days < 1 ? 'restarted within the last day' : `up for ${days} ${days === 1 ? 'day' : 'days'}`);
    } catch {
        live.textContent = 'The server isn\'t answering right now';
    }
})();

// A small version of MatchWire's rule matching: 0 and 1 must match, X matches anything.
(() => {
    const INPUTS = ['Clock', 'Data', 'Busy', 'Timer'];
    const RULES = [
        ['XXX1', 'Time\'s up, stop'],
        ['111X', 'Read a 1'],
        ['101X', 'Read a 0'],
        ['X00X', 'Start receiving'],
        ['XXXX', 'Wait']
    ];
    const inputs = [1, 0, 1, 0];
    const table = document.getElementById('rules');

    function draw() {
        const matches = RULES.map(([pattern]) => [...pattern].every((bit, i) => bit === 'X' || Number(bit) === inputs[i]));
        const winner = matches.indexOf(true);
        table.querySelector('tbody').innerHTML = RULES.map(([pattern, action], i) =>
            `<tr class="${i === winner ? 'match winner' : matches[i] ? 'match' : ''}">`
            + [...pattern].map(bit => `<td${bit === 'X' ? ' class="any"' : ''}>${bit}</td>`).join('')
            + `<td>${action}</td></tr>`).join('');
        table.querySelectorAll('thead button').forEach((button, i) => { button.textContent = inputs[i]; });
    }

    table.querySelector('thead').innerHTML = '<tr>' + INPUTS.map(name =>
        `<th scope="col">${name}<button type="button" aria-label="Flip ${name}"></button></th>`).join('')
        + '<th scope="col">What it does</th></tr>';
    table.querySelectorAll('thead button').forEach((button, i) => {
        button.addEventListener('click', () => { inputs[i] = 1 - inputs[i]; draw(); });
    });
    draw();
})();
