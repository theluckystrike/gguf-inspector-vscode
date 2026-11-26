'use strict';
module.exports = {
  prefix: 'zovoGguf',
  triesKey: 'zovoGguf.proTrial',
  slot: '#protools',
  tools: [
    { id: 'auditModel', title: 'Audit GGUF VRAM, quantization and license', command: 'zovoGguf.auditModel' },
    { id: 'diffModels', title: 'Compare two GGUF model files', command: 'zovoGguf.diffModels' },
    { id: 'exportModelCard', title: 'Export GGUF model card and tensor CSV', command: 'zovoGguf.exportModelCard' },
  ],
};
