/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** Absolute backend API origin (e.g. https://api.example.com). Empty → relative /api/v1. */
  readonly VITE_API_BASE_URL?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
