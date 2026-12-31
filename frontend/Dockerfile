# syntax=docker/dockerfile:1
# Build context = frontend/:  docker build --build-arg VITE_API_URL=https://api.example.com frontend

# ---------- build ----------
FROM node:26-alpine AS build
WORKDIR /app
COPY package.json package-lock.json ./
RUN --mount=type=cache,target=/root/.npm npm ci --no-audit --no-fund
COPY . .
# Public value, baked into the JS bundle at build time.
ARG VITE_API_URL=http://localhost:8000
ENV VITE_API_URL=${VITE_API_URL}
RUN npm run build

# ---------- serve: nginx as non-root on :8080 ----------
FROM nginxinc/nginx-unprivileged:1.27-alpine AS runtime
# API_ORIGIN goes into the Content-Security-Policy (connect-src) at container start.
ARG VITE_API_URL=http://localhost:8000
ENV API_ORIGIN=${VITE_API_URL}
COPY nginx.conf.template /etc/nginx/templates/default.conf.template
COPY --from=build /app/dist /usr/share/nginx/html
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=3s CMD wget -qO- http://127.0.0.1:8080/ >/dev/null || exit 1
