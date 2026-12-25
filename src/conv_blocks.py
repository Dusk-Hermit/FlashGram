"""Store the three causal convolution inputs at each reusable Qwen30 KV block boundary."""
import torch


def plan(runner,batch,previous):
    tables=runner.block_tables
    if len(tables.block_sizes)!=1 or tables.cp_size!=1:
        raise ValueError('Qwen30 conv checkpoints require one full-attention TP block table')
    size=tables.block_sizes[0]
    table=tables.block_tables[0].gpu
    def device_ids(items):return torch.as_tensor(items,device=table.device,dtype=torch.long)
    restores=[];writes=[]
    for i,(rid,slot,start,n) in enumerate(zip(batch.req_ids,batch.idx_mapping_np,
                                            batch.num_computed_tokens_np,batch.num_scheduled_tokens)):
        slot,start,n=int(slot),int(start),int(n)
        if start and previous.get(slot)!=(rid,start):
            if start%size:raise ValueError(f'cached start {start} is not a KV block boundary')
            restores.append((slot,start//size-1))
        for end in range((start//size+1)*size,start+n+1,size):
            writes.append((slot,end//size-1,i,int(batch.query_start_loc_np[i])+end-start-1))
    def physical(entries):
        slots=device_ids([x[0] for x in entries])
        blocks=table[slots,device_ids([x[1] for x in entries])].long()
        return slots,blocks
    return dict(count=runner.kv_cache_config.num_blocks,restore=physical(restores) if restores else None,
                write=(*physical(writes)[1:],device_ids([x[2] for x in writes]),device_ids([x[3] for x in writes])) if writes else None)


def restore(unit,step,group):
    if not getattr(step,'checkpoints',None):return
    info=step.checkpoints
    width=unit.history.shape[-1]
    tp=group.world_size if group else 1
    if width%tp:raise ValueError('hidden width is not TP divisible')
    if not hasattr(unit,'conv_blocks'):
        unit.conv_blocks=unit.history.new_empty((info['count'],3,width//tp))
    if info['restore'] is not None:
        slots,blocks=info['restore']
        histories=unit.conv_blocks[blocks]
        if group:histories=group.all_gather(histories,dim=-1)
        unit.history[slots]=histories


def save(unit,step,group,lagged):
    if not getattr(step,'checkpoints',None) or step.checkpoints['write'] is None:return
    blocks,req,idx=step.checkpoints['write']
    width=unit.conv_blocks.shape[-1]
    begin=(group.rank_in_group if group else 0)*width
    unit.conv_blocks[blocks]=torch.stack([lagged(req,idx,i)[:,begin:begin+width] for i in (2,1,0)],dim=1)
