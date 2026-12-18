'use strict';
// The supplied episode_39_habitat_replay.mp4 has 12 distinct VLM panels.
// {name|x,y} and [name|x,y] denote the recording's object and target tags.
// Pin positions are percentages of the separate, single-camera Habitat view.
const traceSeconds=6;
const traceSteps=[
  {
    frame:0, task:0, action:'Turn right',
    pin:['Kitchen island',83,43,59,30],
    brief:'The *kitchen island* is on my right. I need to ~turn right~ to face the sink and oven.',
    text:'I am seeing the first view. To my left, there is a large glass sliding door leading to a deck. In front of me is a spacious family room with a living room seating area and a kitchen island. To my right, I see the kitchen area featuring a white kitchen island in the foreground and a kitchen counter with {sink|781,200} and {oven|754,210} in the background. The current subtask is to walk into the kitchen area and proceed by the sink and oven. Since the kitchen entrance and the required landmarks are currently situated to my right, I need to rotate my heading to face them. I will turn right to face [floor|819,471].'
  },
  {
    frame:21, task:0, action:'Move forward',
    pin:['Kitchen island',25,43,19,31], goalLabel:[66,43],
    brief:'I now face the *island*. The sink and oven are still ahead, so I’ll ~enter the kitchen~.',
    text:'I turned about 90 degrees right to face the kitchen area and the dining table. To my left, I see a spacious family room with a dark blue sectional sofa and a coffee table. In front of me is a white kitchen island in the foreground and a kitchen counter with {sink|444,264} and {oven|412,284} in the background. To my right, there is a long wooden dining table with chairs and a white cabinet against a grey wall. The current subtask is to walk into the kitchen area and proceed by the sink and oven. Since I have already rotated my heading to face the kitchen entrance, I am now ready to enter. The subtask is not complete because I have not yet entered the kitchen or passed the sink and oven. I need to move forward into the kitchen space to begin the route. I will move straight onto the floor leading into the kitchen. I will move toward [floor leading into the kitchen|459,512].'
  },
  {
    frame:59, task:0, action:'Move forward',
    pin:['Sink',43,29,21,36], goalLabel:[64,45],
    brief:'I’ve entered the kitchen, but the *sink* is still ahead. I’ll ~move farther into the aisle~.',
    text:'I moved about 2.4 m forward, entering the kitchen area and passing the white island to face the kitchen counter and sink. To my left, I see the family room with a large dark sectional sofa. In front of me is the kitchen workspace featuring a white kitchen island in the foreground and a kitchen counter with {sink|452,275} and {oven|454,350} in the background. To my right, there is a grey wall with framed posters and a white cabinet. The current subtask is to walk into the kitchen area and proceed by the sink and oven. Since I have already rotated my heading and am now facing the kitchen entrance, I am ready to continue. The subtask is not complete because I have not yet passed the sink or the oven. I need to move forward into the kitchen space to begin the route. I will move straight onto the floor leading into the kitchen. I will move toward [floor leading into the kitchen|446,558].'
  },
  {
    frame:104, task:0, action:'Move forward',
    pin:['Oven',55,53,75,31], goalLabel:[21,43],
    brief:'The *oven* is on my right and the hallway is ahead. I’ll ~follow the aisle~ past the appliances.',
    text:'I moved about 2.1 m forward, passing the kitchen island and entering the kitchen workspace to face the sink and oven. To my left, I see the white kitchen island with {sink|214,444} and the family room in the background. In front of me is a kitchen workspace featuring a stainless steel refrigerator on the left and a counter with {oven|525,524} and {sink|516,321} on the right. Straight ahead is a {hallway|452,320} leading to a doorway. To my right, there is a kitchen counter with a grey tiled backsplash and white cabinets. The current subtask is to walk into the kitchen area and proceed by the sink and oven. Since I have already entered the kitchen and am facing the workspace, I am ready to continue. The subtask is not complete because I have not yet passed the sink or the oven. I need to move forward through the kitchen aisle to begin passing these landmarks. I will move straight onto the floor leading into the kitchen aisle. I will move toward [floor leading into the kitchen aisle|467,551].'
  },
  {
    frame:131, task:0, action:'Move forward',
    pin:['Hallway',48,36,24,31], goalLabel:[75,47],
    brief:'I can see the *hallway* beyond the counters. I’ll ~continue straight~ until I pass the oven.',
    text:'I moved about 2.0 m forward, passing the kitchen island and refrigerator to proceed down the aisle alongside the oven and sink. To my left, I see the side of a large stainless steel refrigerator and the edge of the kitchen island. In front of me is a kitchen aisle leading straight to a {hallway|492,360} in the distance. To the right of the aisle are built-in {oven|584,550} and {sink|444,350} units. To my right, there is a kitchen counter with a grey tiled backsplash and white cabinets. The current subtask is to walk into the kitchen area and proceed by the sink and oven. Since I have already entered the kitchen and am facing the workspace, I am ready to continue. The subtask is not complete because I have not yet passed the sink or the oven. I need to move forward through the kitchen aisle to begin passing these landmarks. I will move straight onto the floor leading into the kitchen aisle. I will move toward [floor leading into the kitchen aisle|497,534].'
  },
  {
    frame:154, task:1, action:'Move forward',
    pin:['Hallway',47,41,23,32], goalLabel:[74,43],
    brief:'I’ve passed the sink and oven. The *hallway* is straight ahead, so I’ll ~move to its entrance~.',
    text:'I moved about 2.0 m forward, passing the refrigerator and proceeding down the kitchen aisle alongside the built-in oven and sink. To my left, I see a kitchen counter with a white surface and a stainless steel {sink|104,464} against a dark grey tiled backsplash. In front of me is a narrow kitchen aisle leading straight to a {hallway|487,414} in the distance. To the right of the aisle are built-in {oven|618,850} and {sink|350,464} units. To my right, there is a kitchen counter with a grey tiled backsplash and white cabinets. Because I have successfully entered the kitchen area and passed the sink and oven as required, the previous subtask is complete. I am now executing the next subtask: walk straight into the hallway and turn right into the little room. The current subtask is not complete because I have not yet entered the hallway or made the necessary right turn. I need to move straight through the kitchen aisle to reach the hallway entrance. I will move straight onto the floor leading into the hallway. I will move toward [floor leading into the hallway|489,534].'
  },
  {
    frame:179, task:1, action:'Turn right',
    pin:['Little room',85,42,64,31], goalLabel:[51,54],
    brief:'The bathroom is ahead. The rug and furniture identify the *little room* on my right, so I’ll ~turn right~.',
    text:'I moved about 2.0 m forward, passing through the kitchen aisle and exiting the kitchen to reach the previously labeled hallway. I am now standing at the end of the kitchen aisle, facing a {hallway|500,750} with a white wall on the left and a doorway leading to a bathroom straight ahead. To my right, there is a spacious room with a rug and furniture, which appears to be the {little room|801,650} mentioned in the instructions. The current subtask is to walk straight into the hallway and turn right into the little room. This subtask is not complete because I have not yet entered the hallway or made the necessary right turn. I need to rotate my orientation to properly align with the hallway entrance and the path leading to the little room. I will turn right to face [floor|625,655].'
  },
  {
    frame:199, task:1, action:'Move forward',
    pin:['Little room',36,39,60,32], goalLabel:[59,56],
    brief:'After turning right, I can see the rug in the *little room*. I’ll ~cross the hallway~ toward it.',
    text:'I turned about 90 degrees right to face the spacious room with a rug and furniture, which is the {little room|429,650}. To my left, there is a doorway leading into a bathroom with a white vanity and sink. In front of me, I see the entrance to the {hallway|444,650} on the left side of the view, while the {little room|429,650} with a large rug and furniture is directly ahead and slightly to the right. To my right, there are dark wooden shelves and the kitchen counter with a sink. The current subtask is to walk straight into the hallway and turn right into the little room. This subtask is not complete because I have not yet entered the hallway or made the necessary right turn. I need to move forward into the hallway to position myself for the upcoming right turn. I will move straight onto the floor leading into the hallway. I will move toward [floor leading into the hallway|430,646].'
  },
  {
    frame:231, task:2, action:'Turn left',
    pin:['Bedroom',14,34,39,30], goalLabel:[37,55],
    brief:'I’ve reached the room with the rug. The *bedroom* is on my left, so I’ll ~turn toward the doorway~.',
    text:'I moved about 1.8 m forward and turned about 30 degrees left, passing through the hallway and entering the spacious room with a rug and furniture. I am now standing in the hallway area, facing the entrance to the {little room|524,560} which is directly ahead. To my left, there is a doorway leading into a bedroom with a bed and orange chairs, which is the {hallway|207,750} mentioned in the instructions. To my right, there are dark wooden shelves and the kitchen counter. Because I have successfully walked straight into the hallway and turned right into the little room as required, the previous subtask is complete. I am now executing the final subtask: turn left and walk into the bedroom, stopping by the corner of the bed. This subtask is not complete because I have not yet made the necessary left turn or entered the bedroom. I need to rotate my orientation to face the bedroom doorway on the left. I will turn left to face [floor|325,774].'
  },
  {
    frame:251, task:2, action:'Move forward',
    pin:['Bedroom',69,36,45,26], goalLabel:[40,53],
    brief:'The bed is visible through the *bedroom doorway*. I still need to ~move through the opening~.',
    text:'I turned about 90 degrees left to face the bedroom doorway and the hallway leading to the kitchen. I am now standing in the hallway area, facing a white wall with a closed door directly ahead. To my left, there is a doorway leading into a kitchen area with cabinets and a poster on the wall. To my right, I see the entrance to the bedroom which is the {hallway|775,450} mentioned in the instructions. Inside the bedroom, I can see a bed with {corner of the bed|775,350} visible in the distance, along with a desk and a rug. The current subtask is to turn left and walk into the bedroom, stopping by the corner of the bed. This subtask is not complete because I have not yet entered the bedroom or reached the corner of the bed. I need to move forward into the bedroom doorway to begin the sequence. I will move straight onto the floor leading into the bedroom doorway. I will move toward [floor leading into the bedroom doorway|556,655].'
  },
  {
    frame:280, task:2, action:'Move forward',
    pin:['Bed corner',45,48,24,29], goalLabel:[74,54],
    brief:'I’m at the bedroom entrance. The *bed corner* is still ahead, so I’ll ~move closer~ before stopping.',
    text:'I moved about 1.5 m forward, passing through the doorway and entering the bedroom. I am now standing at the entrance of the bedroom, facing a bed with {corner of the bed|476,488} visible in the distance. To my left is a white cabinet with long silver handles, and to my right are the hallway area with a rug and furniture. The current subtask is to turn left and walk into the bedroom, stopping by the corner of the bed. This subtask is not complete because I have not yet made the necessary left turn or reached the corner of the bed. I need to move forward into the bedroom doorway to begin the sequence. I will move straight onto the floor leading into the bedroom doorway. I will move toward [floor leading into the bedroom doorway|497,635].'
  },
  {
    frame:305, task:2, action:'Stop',
    pin:['Bed corner',49,50,71,33],
    brief:'I’m beside the *corner of the bed*. This is the final landmark, so I can ~stop here~.',
    text:'I moved about 1.4 m forward, entering the bedroom and walking across the floor toward the bed. I am now standing inside the bedroom, facing a large bed with white linens and brown pillows. To my left is a wooden nightstand with a lamp, and to my right is a white wall and a door frame. Directly ahead, I can see {corner of the bed|492,500} in the distance near a window with a chair. The current subtask is to turn left and walk into the bedroom, stopping by the corner of the bed. Since I have already entered the bedroom and am now standing right next to the bed, I have reached the final destination. This is the last subtask, and because it is complete, I should stop here now.'
  }
];
