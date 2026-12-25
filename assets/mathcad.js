const input = document.getElementById('mathcadInput');
const output = document.getElementById('latexOutput');
const preview = document.getElementById('preview');
const statusMessage = document.getElementById('statusMessage');
const copyButton = document.getElementById('copy');

let latest = 0;
async function convert() {
    const id = ++latest;
    const expression = input.value.trim();
    let latex = '';
    let message = '';
    if (expression) {
        try {
            ({ latex } = await callApi('/mathcad_to_latex', { expression }));
        } catch (error) {
            message = error.message;
        }
    }
    if (id !== latest) return; // the text has changed since
    output.textContent = latex;
    statusMessage.textContent = message;
    copyButton.disabled = !latex;
    preview.textContent = latex && `\\[ ${latex} \\]`;
    // Until MathJax has loaded this does nothing; it then renders the page by itself.
    await window.MathJax?.typesetPromise?.([preview]);
}

let timer;
input.addEventListener('input', () => {
    clearTimeout(timer);
    timer = setTimeout(convert, 300);
});

document.querySelectorAll('.chips button').forEach(button => button.addEventListener('click', () => {
    input.value = button.textContent;
    convert();
    input.scrollIntoView({ block: 'center' });
}));

copyButton.addEventListener('click', async () => {
    await navigator.clipboard.writeText(output.textContent);
    copyButton.textContent = 'Copied';
    setTimeout(() => { copyButton.textContent = 'Copy'; }, 2000);
});

convert();
