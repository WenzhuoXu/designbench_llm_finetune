#!/bin/bash
cd /project/community/wxu2/dopt_b1_9b/mfr1_cause
/project/community/wxu2/envs/verl/bin/python mfr1_cause2.py /project/community/wxu2/dopt_b1_9b/mfr1_cause/out > run2.log 2>&1
echo EXIT $? >> run2.log
mkdir -p xfer2 && cp out/G_t3_heldout.json xfer2/ && touch -d "5 minutes ago" xfer2/*
