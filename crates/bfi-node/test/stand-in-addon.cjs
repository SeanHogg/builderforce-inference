'use strict';
/** The addon's `support`, whose probes the test settles. */
const probes = [];
const support = () => new Promise((resolve, reject) => probes.push({ resolve, reject }));
module.exports = { probes, support };
