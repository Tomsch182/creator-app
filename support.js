/* Minimal standalone runtime for the Creator App preview.
   Renders the <x-dc> template (sc-for, sc-if, {{bindings}}) with the page's Component class. */
(function () {
  'use strict';
  function DCLogic(props) { this.props = props || {}; this.state = {}; }
  DCLogic.prototype.setState = function (patch) {
    var p = typeof patch === 'function' ? patch(this.state) : patch;
    this.state = Object.assign({}, this.state, p);
    if (this.__schedule) this.__schedule();
  };
  window.DCLogic = DCLogic;

  var reuse = null; // existing <video> elements by src, kept across renders so playback isn't reset

  var ONE = /^\{\{\s*([^}]+?)\s*\}\}$/;
  var ANY = /\{\{\s*([^}]+?)\s*\}\}/g;

  function lookup(expr, scope) {
    expr = expr.trim();
    if (expr === 'true') return true;
    if (expr === 'false') return false;
    if (expr === 'null') return null;
    if (/^-?\d+(\.\d+)?$/.test(expr)) return Number(expr);
    var neg = false;
    while (expr.charAt(0) === '!') { neg = !neg; expr = expr.slice(1).trim(); }
    var parts = expr.split('.');
    var v;
    for (var s = scope; s; s = s.__parent) {
      if (Object.prototype.hasOwnProperty.call(s.vars, parts[0])) { v = s.vars[parts[0]]; break; }
    }
    for (var i = 1; i < parts.length && v != null; i++) v = v[parts[i]];
    return neg ? !v : v;
  }
  function interp(str, scope) {
    var m = str.match(ONE);
    if (m) return lookup(m[1], scope);
    return str.replace(ANY, function (_, e) { var v = lookup(e, scope); return v == null || v === false ? '' : String(v); });
  }

  function renderChildren(srcParent, out, scope, keyBase) {
    var kids = srcParent.childNodes;
    for (var i = 0; i < kids.length; i++) renderNode(kids[i], out, scope, keyBase + '.' + i);
  }

  function renderNode(src, out, scope, key) {
    if (src.nodeType === 3) {
      var t = src.nodeValue;
      if (t.indexOf('{{') < 0) { out.appendChild(document.createTextNode(t)); return; }
      var v = t.replace(ANY, function (_, e) { var r = lookup(e, scope); return r == null || r === false ? '' : String(r); });
      out.appendChild(document.createTextNode(v));
      return;
    }
    if (src.nodeType !== 1) return;
    var tag = src.tagName.toLowerCase();
    if (tag === 'sc-for') {
      var list = interp(src.getAttribute('list') || '', scope) || [];
      var as = src.getAttribute('as') || 'item';
      for (var i = 0; i < list.length; i++) {
        var vars = {}; vars[as] = list[i]; vars[as + 'Index'] = i;
        renderChildren(src, out, { vars: vars, __parent: scope }, key + '[' + i + ']');
      }
      return;
    }
    if (tag === 'sc-if') {
      if (interp(src.getAttribute('value') || '', scope)) renderChildren(src, out, scope, key);
      return;
    }
    if (tag === 'video' && reuse) {
      var vsrc = interp(src.getAttribute('data-src') || '', scope);
      if (vsrc && reuse[vsrc]) { out.appendChild(reuse[vsrc]); delete reuse[vsrc]; return; }
    }
    var el = src.namespaceURI && src.namespaceURI !== 'http://www.w3.org/1999/xhtml'
      ? document.createElementNS(src.namespaceURI, src.tagName)
      : document.createElement(tag);
    el.setAttribute('data-k', key);
    var valueProp;
    for (var a = 0; a < src.attributes.length; a++) {
      var at = src.attributes[a], name = at.name, raw = at.value;
      if (name.indexOf('hint-') === 0) continue;
      if (name === 'data-src') name = 'src'; // templates use data-src so the hidden template itself loads nothing
      var val = raw.indexOf('{{') >= 0 ? interp(raw, scope) : raw;
      if (/^on[a-z]+$/i.test(name)) {
        if (typeof val !== 'function') continue;
        var ev = name.slice(2).toLowerCase();
        if (ev === 'change' && (tag === 'input' || tag === 'textarea')) ev = 'input';
        el.addEventListener(ev, val);
        continue;
      }
      if (name === 'value' && (tag === 'input' || tag === 'textarea' || tag === 'select')) { valueProp = val; continue; }
      if (val === false || val == null) continue;
      if (val === true) { el.setAttribute(name, name.indexOf('aria-') === 0 ? 'true' : ''); continue; }
      el.setAttribute(name, String(val));
    }
    renderChildren(src, el, scope, key);
    if (valueProp !== undefined) el.value = valueProp == null ? '' : String(valueProp);
    out.appendChild(el);
  }

  function boot() {
    var host = document.querySelector('x-dc');
    var script = document.querySelector('script[data-dc-script]');
    if (!host || !script) return;
    var helmet = host.querySelector('helmet');
    if (helmet) { while (helmet.firstChild) document.head.appendChild(helmet.firstChild); helmet.remove(); }
    var tpl = document.createElement('template');
    tpl.innerHTML = host.innerHTML;
    host.remove();
    var Component = (0, eval)('(function(){' + script.textContent + '\n;return Component;})()');
    var root = document.createElement('div');
    root.id = 'app';
    document.body.insertBefore(root, document.body.firstChild);
    var inst = new Component({});
    var pending = false;
    function render() {
      pending = false;
      var active = document.activeElement, k = active && active.getAttribute && active.getAttribute('data-k');
      var selS, selE;
      try { selS = active.selectionStart; selE = active.selectionEnd; } catch (e) {}
      reuse = {};
      root.querySelectorAll('video').forEach(function (v) { reuse[v.getAttribute('src')] = v; });
      var frag = document.createDocumentFragment();
      renderChildren(tpl.content, frag, { vars: inst.renderVals() }, 'r');
      root.replaceChildren(frag);
      reuse = null;
      if (k) {
        var n = root.querySelector('[data-k="' + k + '"]');
        if (n) { n.focus({ preventScroll: true }); try { if (selS != null) n.setSelectionRange(selS, selE); } catch (e) {} }
      }
    }
    inst.__schedule = function () { if (!pending) { pending = true; Promise.resolve().then(render); } };
    render();
    if (inst.componentDidMount) inst.componentDidMount();
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot); else boot();
})();
