#!/bin/bash
cd /project/community/wxu2/dopt_b1_9b/mfr1_cause
/project/community/wxu2/envs/verl/bin/python mfr1_cause.py /project/community/wxu2/dopt_b1_9b/mfr1_cause/out > run.log 2>&1
echo EXIT $? >> run.log
