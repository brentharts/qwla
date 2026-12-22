# Primes, the monotile and shtukas: what is a theorem and what is a picture

A note came in with Stage 10h (`shutka-monotile.odt`): four scripts and a table of analogies between a "prime circle sieve" on the number line, the Einstein monotiles, and the shtukas of the Langlands programme. The note says itself that no theorem links the three. This page sorts its rows into what is proved, what is a computation one can run, and what is a metaphor, and records the one thing that was taken from it into the repository: the method of Stage 10h.

## 1. The table, sorted

| Row of the note | Status | What is actually known |
|---|---|---|
| A local rule (circles of diameter `k` landing on multiples of `k`) produces a globally erratic set (the primes) | Definition | This is the sieve of Eratosthenes drawn as arcs. The circles add nothing to the sieve: a chain of diameter `k` hits every multiple of `k` by construction. |
| A local matching rule forces a globally non-periodic tiling | Theorem | Smith, Myers, Kaplan, Goodman-Strauss (2023, 2024): the hat and the Spectre tile the plane only aperiodically. |
| Both "sit on the boundary between local order and global irregularity" | Metaphor | The two kinds of irregularity are different in kind. The primes have density zero and no diffraction of the tiling sort at all (see section 2); the Spectre tilings are **model sets**: Baake, Gähler, Mazáč and Sadun show that every Spectre tiling has pure point dynamical spectrum and pure point diffraction, from a 4:2 cut-and-project scheme with windows of Rauzy-fractal type (arXiv:2411.15503), and Baake, Gähler, Mazáč and Mitchell compute the diffraction explicitly (arXiv:2502.03268). "Sharp Bragg peaks like the Fourier transform of the primes", as the note puts it, is wrong in its second half. |
| Metatiles and supertiles form an inflation hierarchy "analogous to prime powers `p, p^2, p^3`" | Metaphor | Inflation multiplies lengths by one fixed number (`sqrt(4 + sqrt15)` for the Spectre); prime powers do not share a ratio. The one genuine common structure is self-similarity under a group action, and that is all. |
| The `sqrt N` cutoff of the sieve "as" the local legality of a patch | Metaphor | The cutoff is `sqrt N` because a composite has a factor at most `sqrt N`. Local legality in a tiling has a recognisability radius that grows with the level (Stage 9n), not a square root of anything. |
| Frobenius as "rotation", a composite "knot" as a shtuka with many legs, a prime as one leg | Metaphor | No statement here can be made true or false. The shtuka rows are motivation at most and are not used anywhere in this repository. |
| Primes "resist periodic lattices" like a tiling "forbids translational symmetry" | Metaphor, with a theorem next to it | The theorem that does sit here is about a sieve-defined set that is *not* the primes: the square-free integers (and the visible lattice points) are a model set with an adelic internal space and have **pure point diffraction**, Baake, Moody and Pleasants (2000). A sieve that removes multiples of `p^2` leaves a quasicrystal; the sieve that removes multiples of `p` leaves a set of density zero. If the note wants a bridge from sieving to the monotile that is a theorem, it is this one. |

## 2. The four scripts

1. **Prime circle sieve** (matplotlib): draws the sieve. Not ported; it computes nothing that `sympy.primerange` does not.
2. **Diffraction of a periodic lattice, a Fibonacci chain, and the prime indicator `1_P(n)`**: the first two panels are correct and standard (Bragg peaks on a lattice; Bragg peaks on `Z + Z/phi`). The prime panels are not a diffraction in the sense of the other two: the prime indicator has density `1/ln n -> 0`, so its spectrum is dominated by the drift and has no Bragg peaks that grow like `N`. The script's own text says as much. The method of this script, the same spectrum for the object and for periodic, quasi-periodic and random controls at equal length, is what Stage 10h applies to the ribbon word.
3. **Log-space Fourier transform of the von Mangoldt function against the zeros of zeta**: correct and classical. By the explicit formula, `psi(e^u) - e^u` is a sum of `cos(gamma_k u)` over the nontrivial zeros, so a transform in `u = ln n` peaks near the `gamma_k`. The peaks sharpen as `2 pi / ln N`, not as `1/N`: they are not Bragg peaks either, and the script is a way of seeing the zeros, not of finding them.
4. **The same with a NUFFT at `N` of a few million, with a peak-to-zero error table**: an engineering extension of 3. The note's own caveats (Rayleigh spacing 0.43 at `N = 2 x 10^6`, sidelobes mistaken for zeros 13 and 14) are right.

None of the four was added to the repository. Their one transferable idea is the comparison panel, and that is in `figures/ribbon_diffraction.png`.

![Spectra of the ribbon rotation, the Fibonacci word, the square-free numbers and the primes, and the height of the strongest peak against length](figures/sieve_spectra.png)

**Figure.** (a) Peak height per site, `|sum_n (w_n - mean) e^(-2 pi i f n)| / N`, at `N = 2^16`. The ribbon row is the ideal rotation of slope `2 - 2 sqrt6/3` that Stage 10i derives, not a measured chain word. (b) The strongest peak of each against `N`. For the two rotations and the square-free numbers it stays constant from `N = 2^10` to `2^22`, as a Bragg peak must; for the primes it falls like `1/ln N`; for the ribbon letters in random order it falls like noise. The primes do show peaks, at simple fractions: every prime but 2 is odd, so the peak at 1/2 has height 1 *per prime*. It fades per site only because the primes thin out. That is the difference section 1 draws between removing multiples of `p^2` and multiples of `p`. Drawn by `make_note_figures.py sieve_spectra`.

## 3. What was done instead (Stage 10h)

The question the note's second script asks, "is this sequence periodic, quasi-periodic or random?", has a sharp answer for the sequence this repository produces: the word a ribbon spells (Stages 9u to 10g). Read as turn against straight, it is a **Sturmian word**, the coding of one circle rotation of slope `alpha = 0.3670071 +- 6 x 10^-7`, the same for every chain of every tree up to level 8, consistent with `2 - 2 sqrt6 / 3`. Its diffraction is pure point with Bragg peaks at `m alpha` and the intensities `N (sin(pi m alpha) / (pi m))^2`, measured to 1%. So the ribbon is, in the note's language, on the "quasicrystal" side of the table together with the Fibonacci chain, and nothing in it is on the side of the primes.

The one way the primes do enter is as the contrast. A Sturmian word is a sieve with a single condition: `n` is a turn if and only if the fractional part of `n alpha + rho` falls in an interval of length `alpha`. The primes are a sieve with infinitely many conditions, one congruence per prime, with no internal space of finite dimension in which they become a window. That is the whole difference between a model set and the primes, and it is why one has Bragg peaks and the other has the zeros of zeta.

## 4. Reading

- D. Smith, J. S. Myers, C. S. Kaplan, C. Goodman-Strauss, *An aperiodic monotile* (2023) and *A chiral aperiodic monotile* (2024).
- M. Baake, F. Gähler, J. Mazáč, L. Sadun, *On the long-range order of the Spectre tilings*, arXiv:2411.15503: pure point spectrum, 4:2 cut-and-project with Rauzy-fractal windows.
- M. Baake, F. Gähler, J. Mazáč, A. Mitchell, *Diffraction of the Hat and Spectre tilings and some of their relatives*, arXiv:2502.03268.
- M. Baake, R. V. Moody, P. A. B. Pleasants, *Diffraction from visible lattice points and kth power free integers*, Discrete Math. 221 (2000): the sieve-defined sets that are quasicrystals.
- M. Morse, G. A. Hedlund, *Symbolic dynamics II: Sturmian trajectories* (1940): balanced aperiodic words are the codings of rotations. M. Lothaire, *Algebraic Combinatorics on Words*, chapter 2, for the mechanical-word form used in `ribbon_diffraction.py`.
- M. Baake, U. Grimm, *Aperiodic Order, vol. 1* (2013), chapters 4 and 9: Sturmian and substitution sequences, their diffraction, and the intensity formula for a model set with an interval window.
