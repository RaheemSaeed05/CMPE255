# Benchmark data

| Dataset | Source and unit | Prediction and scope |
| --- | --- | --- |
| Titanic | [Data Science Dojo mirror of the labeled Titanic manifest](https://github.com/datasciencedojo/datasets/blob/master/titanic.csv), 891 passenger records | Predict recorded survival (1) from information available at embarkation. Use class, sex, age, sibling/spouse and parent/child counts, fare and port. Passenger ID, name, ticket and cabin never enter the model. Ticket links parties for splitting. |
| Adult Income | Becker and Kohavi, [UCI Adult](https://doi.org/10.24432/C5XW20), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Classify whether a person's recorded income exceeds $50K in the historical census extraction. The cohort uses the 32,561 records supplied in adult.data; adult.test is outside this experiment. |

The program verifies the SHA-256 digest of the source bytes on each run. Files can be retrieved from the URLs in `data_stage.py` if missing. No API key is required.

Adult uses age, work class, education number, marital status, occupation, relationship, capital gain, capital loss, hours per week and country. The education text repeats the numeric education measure. Final census weights describe sampling design. Race and sex are excluded by design, and other variables may still carry correlated information. This is an unweighted person-record benchmark. Capital gain and loss are assumed to be available contemporaneously; this experiment does not forecast future income.

For Adult, exact original records are deduplicated before splitting. Distinct records with the same selected features remain grouped even if labels differ. The historical data provide no stable person or household ID. For Titanic, distinct passenger IDs are preserved. Shared tickets and identical predictor rows are transitively grouped. Some relatives may have traveled on different tickets. These checks address observable overlap only. Split sizes vary from an exact 80/20 fraction because groups remain intact.
