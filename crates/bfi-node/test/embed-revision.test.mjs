// Every embed response of the addon names the recipe's revision.
import { test } from 'node:test';

import { checkEmbedResponse, INPUTS } from '../../../scripts/embed-recipe.mjs';
import { BfiEngine, load, options } from './addon.mjs';

test('every embed response reports the revision of the recipe', options, async () => {
  const engine = await BfiEngine.create({ backend: 'cpu' });
  try {
    await load(engine);
    for (const input of INPUTS) checkEmbedResponse(input, await engine.embed(JSON.stringify({ input })));
  } finally {
    engine.dispose();
  }
});
