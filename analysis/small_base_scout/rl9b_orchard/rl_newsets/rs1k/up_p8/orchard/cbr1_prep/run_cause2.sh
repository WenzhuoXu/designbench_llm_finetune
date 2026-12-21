#!/bin/bash
cd /project/community/wxu2/dopt_b1_9b/cbr1_cause
/project/community/wxu2/envs/verl/bin/python cbr1_cause2.py /project/community/wxu2/dopt_b1_9b/cbr1_cause/out > run2.log 2>&1
echo EXIT $? >> run2.log
