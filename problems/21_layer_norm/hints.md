For input shape (2, 3, 4) and normalized shape 4, sketch the six groups of four numbers. For normalized shape (3, 4), sketch the two groups of twelve. Which axes disappeared in each reduction?

---

Convert an integer normalized shape into a one-element tuple before constructing the parameters. Keep the reduced dimensions as singletons so the mean and variance broadcast back over the input.

---

The mean of the squared centered values gives the population variance. Add epsilon inside the square root. Register the scale and offset as `nn.Parameter` objects so an optimizer can find them.
