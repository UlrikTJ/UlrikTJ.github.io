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
