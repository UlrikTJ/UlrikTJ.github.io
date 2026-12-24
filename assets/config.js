// The API's address. This is the only place to change if the server gets a new name.
const API_BASE = location.hostname === 'localhost'
    ? 'http://localhost:5000'
    : 'https://api.ulriktj.duckdns.org';

// Call the API and return its JSON. Throws an Error with a message fit for showing.
async function callApi(path, body) {
    const options = body === undefined ? {} : {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body)
    };
    let response;
    try {
        response = await fetch(API_BASE + path, options);
    } catch {
        throw new Error('The server can\'t be reached right now.');
    }
    const data = await response.json().catch(() => null);
    if (!response.ok || data === null) {
        throw new Error(data?.error ?? `The server returned an error (${response.status}).`);
    }
    return data;
}
