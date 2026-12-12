#!/bin/sh
# Container start: a mounted volume belongs to root, so hand it to the app user, then drop root.
set -e
if [ "$(id -u)" = 0 ]; then
    chown -R app:app /srv/data
    exec setpriv --reuid=app --regid=app --init-groups "$0"
fi
export HOME=/home/app
alembic upgrade head
exec uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-8000}"
