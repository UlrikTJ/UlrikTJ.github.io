const input = document.getElementById('mathcadInput');
const output = document.getElementById('latexOutput');
const statusMessage = document.getElementById('statusMessage');

function showStatus(message, style) {
    statusMessage.textContent = message;
    statusMessage.className = `small ${style}`;
}

async function convertExpression() {
    const expression = input.value.trim();
    if (!expression) {
        showStatus('Please enter an expression', 'text-danger');
        return;
    }
    showStatus('Converting...', 'text-muted');
    try {
        const { latex } = await callApi('/mathcad_to_latex', { expression });
        output.textContent = latex;
        const preview = document.getElementById('previewContainer');
        preview.textContent = `\\[ ${latex} \\]`;
        showStatus('Converted successfully!', 'text-success');
        await MathJax.typesetPromise([preview]);
    } catch (error) {
        showStatus(error.message, 'text-danger');
    }
}

async function copyToClipboard(button) {
    if (output.textContent === 'Waiting for input...') return;
    await navigator.clipboard.writeText(output.textContent);
    const original = button.innerHTML;
    button.innerHTML = '<i class="bi bi-check"></i> Copied!';
    setTimeout(() => { button.innerHTML = original; }, 2000);
}

input.addEventListener('keydown', event => {
    if (event.ctrlKey && event.key === 'Enter') convertExpression();
});
