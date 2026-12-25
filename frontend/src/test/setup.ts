import { cleanup } from '@testing-library/react';
import { afterEach } from 'vitest';

// Vitest globals are disabled, so Testing Library cannot auto-register its cleanup hook.
afterEach(() => {
  cleanup();
});

// jsdom does not implement scrollIntoView; MultiSelectDropdown calls it when its list opens.
if (!Element.prototype.scrollIntoView) Element.prototype.scrollIntoView = () => {};
