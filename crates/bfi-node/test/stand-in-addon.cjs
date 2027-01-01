'use strict';
/** The addon's interface number, its `support`, whose probes the test settles, an engine that
 *  keeps what `load` was told and gets, for the test to answer, the sizes the test sets, and the
 *  options they were asked with. */
const probes = [];
const support = (onEvent) => {
  probes.push({ resolve: (json) => onEvent('done', json), reject: (e) => onEvent('error', e.message) });
};

const engines = [];
const createEngine = (_backend, onReady) => {
  const engine = {
    /** `chunk <text>`, `end` and `fail <why>`, in the order they came. */
    got: [],
    load(_totalBytes, options, onEvent) {
      engine.options = JSON.parse(options);
      engine.emit = onEvent;
    },
    pushChunk: async (chunk) => void engine.got.push(`chunk ${chunk}`),
    endChunks: () => void engine.got.push('end'),
    failChunks: (why) => void engine.got.push(`fail ${why}`),
  };
  engines.push(engine);
  setImmediate(onReady, 'ready', 'cpu');
  return engine;
};

/** What `expertSizes` answers for a path: `[kind, payload]`. */
const sizes = new Map();
/** The options of each `expertSizes`, as they arrived. */
const sizedWith = [];
const expertSizes = (path, options, onEvent) => {
  sizedWith.push(options);
  setImmediate(onEvent, ...sizes.get(path));
};

/** What `fit` answers for a path: `[kind, payload]`. */
const fits = new Map();
/** The options of each `fit`, as they arrived. */
const fitWith = [];
const fit = (path, options, onEvent) => {
  fitWith.push(options);
  setImmediate(onEvent, ...fits.get(path));
};
module.exports = { INTERFACE: 5, probes, support, engines, createEngine, sizes, sizedWith, expertSizes, fits, fitWith, fit };
