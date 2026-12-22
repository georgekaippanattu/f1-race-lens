# Build the site, then serve it with nginx.
FROM python:3.12-slim AS build
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY racelens racelens
RUN python -m racelens --out site/index.html

FROM nginx:alpine
COPY --from=build /app/site /usr/share/nginx/html
