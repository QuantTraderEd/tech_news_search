import { cleanup } from '@testing-library/react';
import { afterEach } from 'vitest';

// Vitest globals are disabled, so Testing Library cannot auto-register its cleanup hook.
afterEach(() => {
  cleanup();
});
