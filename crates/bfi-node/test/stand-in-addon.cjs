'use strict';
/** The addon's interface number and its `support`, whose probes the test settles. */
const probes = [];
const support = (onEvent) => {
  probes.push({ resolve: (json) => onEvent('done', json), reject: (e) => onEvent('error', e.message) });
};
module.exports = { INTERFACE: 2, probes, support };
