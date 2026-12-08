Save the selected ID before overwriting its slot. Copy the last ID into that slot, then pop the last entry. Try the same steps when the selected slot is already last.

---

For the simulation, imagine numbering the remaining balls. If the first R are red, which values of a random integer identify a red ball? After the draw, update both the number remaining and the count of the color drawn. Reset the counts at the start of each trial.

---

For a stream, keep the first k items. When item i arrives (1-based), draw a slot with rng.randrange(i). Which k possible slot values could replace an existing item? Each current slot must have the same replacement probability.
