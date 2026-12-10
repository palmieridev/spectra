import { defineConfig, envField } from 'astro/config';

export default defineConfig({
  env: {
    schema: {
      PUBLIC_SPECTRA_API_URL: envField.string({
        context: 'client',
        access: 'public',
        default: 'http://127.0.0.1:8000',
        url: true,
      }),
      PUBLIC_SPECTRA_FIXTURE: envField.boolean({
        context: 'client',
        access: 'public',
        default: false,
      }),
    },
  },
});
