const image = document.querySelector('#edited-image');
const caption = document.querySelector('#edited-caption');
const conditions = document.querySelector('.conditions');

conditions.addEventListener('click', (event) => {
  const selected = event.target.closest('button[data-image]');
  if (!selected || selected.getAttribute('aria-pressed') === 'true') return;

  conditions.querySelector('[aria-pressed="true"]').setAttribute('aria-pressed', 'false');
  selected.setAttribute('aria-pressed', 'true');
  image.src = `./assets/${selected.dataset.image}.webp`;
  image.alt = `The same parking lot and brick building with ${selected.dataset.description}`;
  caption.textContent = `${selected.textContent} · FLUX edit`;
});

const copyCitation = document.querySelector('#copy-bibtex');
const citationEntry = document.querySelector('#bibtex-entry');
const citationStatus = document.querySelector('#citation-status');

if (navigator.clipboard) {
  copyCitation.hidden = false;
  copyCitation.addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(citationEntry.textContent);
      citationStatus.textContent = 'BibTeX copied.';
    } catch {
      citationStatus.textContent = 'Select the BibTeX text to copy it.';
    }
  });
}
