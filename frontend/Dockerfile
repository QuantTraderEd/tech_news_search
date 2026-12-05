# syntax=docker/dockerfile:1

# ---------- 1) Build the static SPA bundle with Node ----------
FROM node:22-alpine AS build
WORKDIR /app

COPY package.json package-lock.json ./
RUN npm ci --no-audit --no-fund

COPY . .

# Optional absolute API origin baked into the bundle. Leave empty to use relative /api/v1
# (proxied by nginx below, or by a Firebase Hosting /api/** rewrite).
ARG VITE_API_BASE_URL=""
ENV VITE_API_BASE_URL=${VITE_API_BASE_URL}

RUN npm run build

# ---------- 2) Serve with nginx (SPA fallback + /api/ reverse proxy) ----------
FROM nginx:1.27-alpine AS runtime

# Backend origin for the /api/ proxy (docker-compose service name by default).
ENV API_UPSTREAM=http://backend:8080

# The official nginx entrypoint renders *.template files with envsubst at container start.
COPY nginx.conf /etc/nginx/templates/default.conf.template
COPY --from=build /app/dist /usr/share/nginx/html

EXPOSE 80

HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
  CMD wget -q -O /dev/null http://127.0.0.1/ || exit 1
