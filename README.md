# ulriktj.github.io

My portfolio, with an optical coupling simulator, a Mathcad to LaTeX converter and a
server status dashboard you can use in the browser. GitHub Pages serves the pages from the root of `main`; they call an API that
runs on my own server.

| Path | What it is |
| --- | --- |
| `*.html`, `assets/` | The website. The API's address is in `assets/config.js`. |
| `server/app.py` | The API (Flask) |
| `server/collector.py` | Saves system stats every minute |
| `server/stats_db.py` | The SQLite database, `system_info.db` in the repo root |
| `OpticSimProj/simulator.py` | The simulator the website uses |
| `OpticSimProj/Workspace/` | The original research scripts |
| `deploy/` | systemd units and nginx config |

The converter lives in [Mathcad2LaTex](https://github.com/UlrikTJ/Mathcad2LaTex), which
must be cloned next to this repo.

## Run it locally

The collector only runs on Linux; the rest runs anywhere.

    pip install -r server/requirements.txt pytest
    python server/app.py
    python -m http.server 8080    # in a second terminal, from the repo root

Then open http://localhost:8080. Run the tests with `python -m pytest` on Linux or Windows.

## Deploy

On the server, from the repo root:

    git pull
    ~/myflask_venv/bin/pip install -r server/requirements.txt
    sudo cp deploy/*.service deploy/*.timer /etc/systemd/system/
    sudo systemctl daemon-reload
    sudo systemctl restart flaskserver system_info_db.timer

DuckDNS needs `/etc/duckdns.env`, readable only by root:

    DUCKDNS_DOMAINS=ulriktj
    DUCKDNS_TOKEN=...

Then `sudo systemctl enable --now duckdns.timer`.

The API is served at `api.ulriktj.duckdns.org`. DuckDNS points every name under
`ulriktj.duckdns.org` at the same server; the plain name belongs to Nextcloud. To set up
nginx the first time:

    sudo cp deploy/nginx-ulriktj-api.conf /etc/nginx/sites-available/ulriktj-api
    sudo ln -s /etc/nginx/sites-available/ulriktj-api /etc/nginx/sites-enabled/
    sudo nginx -t && sudo systemctl reload nginx
    sudo certbot --nginx -d api.ulriktj.duckdns.org
