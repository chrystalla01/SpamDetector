package com.group15.server.operations.daemons;

import com.group15.server.operations.common.AbstractOperation;

/**
 * Daemon which periodically clears old, unused user job queues
 */
public class JobQueueCleanup extends AbstractOperation<Boolean>{

    @Override
    public Boolean call() throws Exception {
        return true;
    }

    @Override
    public void cleanClose() {
        
    }

    static private JobQueueCleanup instance;

    static public JobQueueCleanup Init(){
        if(instance == null){
            instance = new JobQueueCleanup();
        }
        return instance;
    }

    private JobQueueCleanup(){

    }
    
}
